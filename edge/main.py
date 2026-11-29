import os
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query
from fastapi import Request, UploadFile, Response
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from edge.detector import Detector
from edge.schemas import (
    HealthResponse,
    ModelResponse,
    PredictionResponse,
)
from edge.metrics import (
    HTTP_REQUESTS,
    HTTP_DURATION,
    PREDICTIONS,
    INFERENCE_DURATION,
    DETECTIONS,
    MODEL_SIZE,
    MODEL_LOADED,
    MODEL_THREADS,
)


MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "models/optimized/ssd_mobilenet_v2_official_int8_fast.tflite",
)

NUM_THREADS = int(os.getenv("NUM_THREADS", "2"))

MAX_IMAGE_SIZE = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    MODEL_LOADED.set(0)

    app.state.detector = Detector(
        model_path=MODEL_PATH,
        threads=NUM_THREADS,
    )

    MODEL_SIZE.set(
        app.state.detector.model_path.stat().st_size
    )

    MODEL_THREADS.set(NUM_THREADS)
    MODEL_LOADED.set(1)

    try:
        yield
    finally:
        MODEL_LOADED.set(0)
        del app.state.detector


app = FastAPI(
    title="Edge Object Detection API",
    description="Lightweight SSD MobileNet V2 inference service",
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)

    start = time.perf_counter()
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
        return response

    finally:
        duration = time.perf_counter() - start

        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")

        HTTP_REQUESTS.labels(
            method=request.method,
            endpoint=endpoint,
            status=str(status),
        ).inc()

        HTTP_DURATION.labels(
            endpoint=endpoint
        ).observe(duration)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    loaded = hasattr(request.app.state, "detector")

    return {
        "status": "healthy" if loaded else "unavailable",
        "model_loaded": loaded,
    }


@app.get("/model", response_model=ModelResponse)
def model_info(request: Request):
    return request.app.state.detector.info()


@app.post("/predict", response_model=PredictionResponse)
def predict(
    request: Request,
    file: UploadFile = File(...),
    threshold: float = Query(
        default=0.5,
        ge=0,
        le=1,
    ),
):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Unsupported image format",
        )

    content = file.file.read(MAX_IMAGE_SIZE + 1)

    if len(content) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the 10 MiB limit",
        )

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Empty image",
        )

    buffer = np.frombuffer(content, dtype=np.uint8)

    try:
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error:
        image = None

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image",
        )

    if image.shape[0] * image.shape[1] > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions exceed the limit",
        )

    result = request.app.state.detector.predict(
        image,
        threshold=threshold,
    )

    PREDICTIONS.inc()

    INFERENCE_DURATION.observe(
        result["inference_ms"] / 1000
    )

    DETECTIONS.inc(result["count"])

    return result
