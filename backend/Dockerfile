FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LOW_RAM_MODE=true \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    CACHE_PATH=/app/data/pipeline_cache.sqlite \
    HF_HOME=/app/hf_cache

RUN mkdir -p /app/data /app/hf_cache

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
