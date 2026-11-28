FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/ssd_mobilenet_v2_official_int8_fast.tflite \
    NUM_THREADS=2

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

COPY edge/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY edge/ /app/edge/

COPY models/optimized/ssd_mobilenet_v2_official_int8_fast.tflite /app/models/

RUN groupadd --system edge && useradd --system --gid edge --no-create-home edge

USER edge

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "edge.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
