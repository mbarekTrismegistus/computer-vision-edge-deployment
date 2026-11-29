from prometheus_client import Counter, Gauge, Histogram


HTTP_REQUESTS = Counter(
    "edge_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)

HTTP_DURATION = Histogram(
    "edge_http_duration_seconds",
    "HTTP request duration in seconds",
    ["endpoint"],
    buckets=(
        0.005, 0.01, 0.025, 0.05,
        0.1, 0.15, 0.2, 0.25,
        0.3, 0.5, 0.75, 1, 2, 5,
    ),
)

PREDICTIONS = Counter(
    "edge_predictions_total",
    "Total successful predictions",
)

INFERENCE_DURATION = Histogram(
    "edge_inference_duration_seconds",
    "Model inference duration in seconds",
    buckets=(
        0.01, 0.025, 0.05, 0.075,
        0.1, 0.125, 0.15, 0.175,
        0.2, 0.25, 0.3, 0.5, 1, 2,
    ),
)

DETECTIONS = Counter(
    "edge_detections_total",
    "Total detected objects",
)

MODEL_SIZE = Gauge(
    "edge_model_size_bytes",
    "Size of the loaded model in bytes",
)

MODEL_LOADED = Gauge(
    "edge_model_loaded",
    "Whether the inference model is loaded",
)

MODEL_THREADS = Gauge(
    "edge_model_threads",
    "Number of inference threads",
)
