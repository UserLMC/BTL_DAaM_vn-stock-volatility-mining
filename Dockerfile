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

# Cài bản PyTorch CPU mới tương thích NumPy 2.x trước, sau đó cài toàn bộ thư viện nghiên cứu & production
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir "torch>=2.5" --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install --no-cache-dir -r requirements/prod.txt

# Kiểm tra cả hai chiều NumPy ↔ PyTorch trước khi đóng gói ứng dụng.
RUN python -m pip install --no-cache-dir "transformers==4.44.2"
RUN python -c "import numpy as np, torch; mask = np.array([[True, False]]); np.testing.assert_array_equal(torch.tensor(mask, dtype=torch.bool).numpy(), mask)"

COPY pipeline.toml README.md ./
COPY src ./src
COPY dashboard ./dashboard
COPY data ./data
COPY reports ./reports
COPY tests ./tests

RUN mkdir -p /app/data/live /app/mlruns

EXPOSE 8000 5000

CMD ["uvicorn", "src.radar.api:app", "--host", "0.0.0.0", "--port", "8000"]
