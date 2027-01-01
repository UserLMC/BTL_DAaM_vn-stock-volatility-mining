FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    TZ=Asia/Ho_Chi_Minh

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
COPY requirements ./requirements

# Cài PyTorch CPU tương thích NumPy 2.x, sau đó cài thư viện production & NLP PhoBERT
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install --no-cache-dir -r requirements/prod.txt && \
    python -m pip install --no-cache-dir "transformers==4.44.2" && \
    python -c "import numpy as np, torch; mask = np.array([[True, False]]); np.testing.assert_array_equal(torch.tensor(mask, dtype=torch.bool).numpy(), mask)"

COPY pipeline.toml README.md ./
COPY src ./src
COPY dashboard ./dashboard
COPY data/calendar ./data/calendar
COPY data/reference ./data/reference
COPY data/preperiod/processed ./data/preperiod/processed
COPY data/absa/phobert_absa.pt ./data/absa/phobert_absa.pt
COPY reports/preperiod ./reports/preperiod

RUN mkdir -p /app/data/live /app/data/live/backups /app/mlruns

EXPOSE 8000

CMD ["uvicorn", "src.radar.api:app", "--host", "0.0.0.0", "--port", "8000"]
