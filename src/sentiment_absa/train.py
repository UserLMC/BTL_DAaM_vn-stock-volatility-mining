"""Train with weak labels and compare against the keyword baseline on reviewed titles."""
from copy import deepcopy

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score
from torch.nn.functional import cross_entropy

from src.radar.plugins import ASPECT_NAMES, KeywordAspectSentimentV1
from src.settings import PROJECT
from .encoder import ROOT, CHECKPOINT, REVISION, cache_features, corpus
from .labels import CLASSES, weak_labels
from .model import AspectModel


def review_sets(frame):
    review = pd.read_csv(ROOT / "review.csv")
    positions = frame.reset_index(names="row")[["row", "title", "url", "trading_date"]]
    joined = review.merge(positions, on=["title", "url"], how="left", validate="one_to_one")
    if set(joined.split) != {"validation", "test"}:
        raise ValueError("Bộ đối chiếu phải gồm Validation và Test.")
    splits = {}
    for split, start, end in (("validation", "2024-01-01", "2024-04-24"),
                              ("test", "2025-03-03", "2025-12-31")):
        sub = joined[joined.split == split]
        if sub.empty or not sub.trading_date.between(start, end).all():
            raise ValueError(f"Thiếu tin hoặc sai kỳ {split}")
        labels = [[CLASSES.index(label) for label in row]
                  for row in sub[list(ASPECT_NAMES)].itertuples(index=False, name=None)]
        splits[split] = (torch.tensor(sub.row.to_numpy()), torch.tensor(labels))
    return splits


def fit(x, y, val_x, val_y, affine):
    torch.manual_seed(42)
    model = AspectModel()
    model.initialize(affine, x)
    optimizer = torch.optim.AdamW([
        {"params": model.head.parameters(), "lr": 0.001},
        {"params": [model.scale, model.bias], "lr": 0.00005},
    ])
    weights = torch.stack([col.bincount(minlength=4) for col in y.T]).clamp_min(1).float().pow(-0.55)
    best_score = -1
    for epoch in range(1, 31):
        model.train()
        for batch in torch.randperm(len(x)).split(128):
            logits = model(x[batch])
            loss = sum(cross_entropy(logits[:, i], y[batch, i], weight=w) for i, w in enumerate(weights))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            guess = model(val_x).argmax(-1)
        score = f1_score(val_y.flatten(), guess.flatten(), labels=[1, 2, 3], average="macro", zero_division=0)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_epoch


def keyword_predictions(titles):
    baseline = KeywordAspectSentimentV1()
    predictions = torch.zeros(len(titles), len(ASPECT_NAMES), dtype=torch.long)
    for i, title in enumerate(titles):
        aspect, value, _ = baseline.score_article(title)
        predictions[i, ASPECT_NAMES.index(aspect)] = 2 + (value > 0) - (value < 0)
    return predictions


def evaluate(frame, features, splits, model):
    metrics, matrices, predictions_by_title = [], [], []
    for split, (rows, truth) in splits.items():
        predictions = {"keyword_v1": keyword_predictions(frame.iloc[rows.tolist()].title),
                       "phobert_absa": model(features[rows]).argmax(-1)}
        for name, guesses in predictions.items():
            details = frame.iloc[rows.tolist()][["url", "trading_date"]].copy()
            details["model"] = name
            details["split"] = split
            for i, aspect in enumerate(ASPECT_NAMES):
                details[aspect] = [CLASSES[index] for index in guesses[:, i].tolist()]
            predictions_by_title.append(details)
            for i, aspect in enumerate((*ASPECT_NAMES, "ALL")):
                y = truth.flatten() if aspect == "ALL" else truth[:, i]
                pred = guesses.flatten() if aspect == "ALL" else guesses[:, i]
                p, r, f, _ = precision_recall_fscore_support(
                    y, pred, labels=[1, 2, 3], average="macro", zero_division=0)
                metrics.append(dict(model=name, split=split, aspect=aspect, pairs=len(y),
                                    precision=p, recall=r, macro_f1=f))
                matrix = confusion_matrix(y, pred, labels=range(4))
                for label, counts in zip(CLASSES, matrix):
                    matrices.append(dict(model=name, split=split, aspect=aspect, actual=label,
                                         **dict(zip(CLASSES, counts))))
    report = PROJECT / "reports/absa"
    report.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(metrics)
    results.to_csv(report / "metrics.csv", index=False)
    pd.DataFrame(matrices).to_csv(report / "confusion.csv", index=False)
    pd.concat(predictions_by_title).to_csv(report / "predictions.csv", index=False)
    print(results[results.aspect == "ALL"].to_string(index=False))


def main():
    frame = corpus().reset_index(drop=True)
    splits = review_sets(frame)
    features, affine = cache_features(frame.tokenized_text.tolist())
    train = frame[frame.trading_date < "2024-01-01"]
    labels = torch.tensor(train.title.map(weak_labels).tolist())
    annotated = train[["ticker", "url", "trading_date", "title"]].copy()
    for i, aspect in enumerate(ASPECT_NAMES):
        annotated[aspect] = [CLASSES[index] for index in labels[:, i].tolist()]
    annotated.to_parquet(ROOT / "weak_train.parquet", index=False)
    rows, truth = splits["validation"]
    model, epoch = fit(features[train.index.to_numpy()], labels, features[rows], truth, affine)
    print(f"Train: {len(train)}, epoch: {epoch}")
    with torch.no_grad():
        evaluate(frame, features, splits, model)
    torch.save(dict(state=model.state_dict(), epoch=epoch, revision=REVISION,
                    classes=list(CLASSES), aspects=list(ASPECT_NAMES), train_size=len(train)), CHECKPOINT)


if __name__ == "__main__":
    main()
