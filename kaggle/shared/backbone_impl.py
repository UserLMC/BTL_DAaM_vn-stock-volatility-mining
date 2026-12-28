from common import MAX_LEN,require
from core import ASPECTS,LEVELS
from pathlib import Path
import copy,torch
from torch import nn
import torch.nn.functional as F
from transformers import RobertaConfig,RobertaModel

work=Path(__file__).parent
device=torch.device('cuda:0')
meta={'aspects':{'8x6':ASPECTS},'levels':{'8x6':LEVELS[:6]}}
def inputs():
    path = work / 'backbone'
    cfg = RobertaConfig.from_pretrained(path, local_files_only=True)
    cfg._attn_implementation = 'eager'
    net = RobertaModel(cfg, add_pooling_layer=False)
    state = torch.load(path / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    state = {k.removeprefix('roberta.'): v for k, v in state.items() if k.startswith('roberta.')}
    state.pop('embeddings.position_ids', None)
    net.load_state_dict(state, strict=True)
    tail = net.encoder.layer[-2:]
    net.encoder.layer = net.encoder.layer[:-2]
    return (net.eval().requires_grad_(False).to(device), tail, cfg.hidden_size)

@torch.no_grad()
def freeze_prefix(net, seq):
    tokens = torch.full((len(seq), MAX_LEN), net.config.pad_token_id, dtype=torch.long)
    for i, row in enumerate(seq):
        tokens[i, :len(row)] = torch.tensor(row)
    tokens = tokens.to(device)
    mask = tokens.ne(net.config.pad_token_id)
    cache = torch.empty((len(seq), MAX_LEN, net.config.hidden_size), device=device, dtype=torch.float16)
    with torch.autocast('cuda', dtype=torch.float16):
        for i in range(0, len(seq), 64):
            if i % 2048 == 0:
                print('GPU cache', i, '/', len(seq), flush=True)
            cache[i:i + 64] = net(input_ids=tokens[i:i + 64], attention_mask=mask[i:i + 64], use_cache=False).last_hidden_state
    require(bool(torch.isfinite(cache[:, 0]).all()), 'NaN/Inf trong cache')
    return (cache, mask)

class Classifier(nn.Module):

    def __init__(self, tail, hidden, schema):
        super().__init__()
        self.layers = copy.deepcopy(tail)
        self.a = len(meta['aspects'][schema])
        self.k = len(meta['levels'][schema])
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, self.a * self.k))

    def forward(self, x, mask):
        bias = (~mask[:, None, None, :]).float() * -10000.0
        x = x.float()
        for layer in self.layers:
            x = layer(x, attention_mask=bias)[0]
        pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.head(pooled).float().reshape(-1, self.a, self.k)

def objective(logits, t, pw, sw):
    valid = t.ne(-100)
    present = t.gt(0)
    detection = F.binary_cross_entropy_with_logits(logits[:, :, 0], present.float(), reduction='none')
    sentiment = F.cross_entropy(logits[:, :, 1:].transpose(1, 2), (t - 1).clamp_min(0), reduction='none')
    a = pw * valid
    b = sw * present
    return (detection * a).sum() / a.sum().clamp_min(1) + (sentiment * b).sum() / b.sum().clamp_min(1)
