import json
from pathlib import Path


OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "dashboards"
    / "edge-monitoring.json"
)

DATASOURCE = {
    "type": "prometheus",
    "uid": "prometheus",
}


def target(query, ref_id="A", legend=""):
    return {
        "datasource": DATASOURCE,
        "expr": query,
        "refId": ref_id,
        "legendFormat": legend,
    }


def panel(
    panel_id,
    title,
    panel_type,
    x,
    y,
    width,
    height,
    targets,
    unit="none",
):
    return {
        "id": panel_id,
        "title": title,
        "type": panel_type,
        "datasource": DATASOURCE,
        "gridPos": {
            "x": x,
            "y": y,
            "w": width,
            "h": height,
        },
        "targets": targets,
        "fieldConfig": {
            "defaults": {
                "unit": unit,
            },
            "overrides": [],
        },
        "options": {},
    }


panels = [
    panel(
        1, "Service Status", "stat",
        0, 0, 6, 4,
        [target('up{job="edge-detector"}')],
    ),
    panel(
        2, "Total Predictions", "stat",
        6, 0, 6, 4,
        [target("edge_predictions_total")],
    ),
    panel(
        3, "Current Throughput", "stat",
        12, 0, 6, 4,
        [target("rate(edge_predictions_total[1m])")],
        "reqps",
    ),
    panel(
        4, "Model Size", "stat",
        18, 0, 6, 4,
        [target("edge_model_size_bytes")],
        "bytes",
    ),
    panel(
        5, "Inference Latency", "timeseries",
        0, 4, 12, 8,
        [
            target(
                "rate(edge_inference_duration_seconds_sum[1m]) "
                "/ rate(edge_inference_duration_seconds_count[1m]) "
                "* 1000",
                "A", "Mean",
            ),
            target(
                "histogram_quantile(0.95, "
                "sum by (le) (rate("
                "edge_inference_duration_seconds_bucket[1m]))) "
                "* 1000",
                "B", "P95",
            ),
        ],
        "ms",
    ),
    panel(
        6, "Prediction Throughput", "timeseries",
        12, 4, 12, 8,
        [
            target(
                "rate(edge_predictions_total[1m])",
                "A", "Predictions/s",
            ),
        ],
        "reqps",
    ),
    panel(
        7, "Process Memory", "timeseries",
        0, 12, 12, 8,
        [
            target(
                'process_resident_memory_bytes{job="edge-detector"}',
                "A", "Process RSS",
            ),
        ],
        "bytes",
    ),
    panel(
        8, "Process CPU Usage", "timeseries",
        12, 12, 12, 8,
        [
            target(
                'rate(process_cpu_seconds_total'
                '{job="edge-detector"}[1m]) * 100',
                "A", "CPU",
            ),
        ],
        "percent",
    ),
    panel(
        9, "HTTP Latency", "timeseries",
        0, 20, 12, 8,
        [
            target(
                'rate(edge_http_duration_seconds_sum'
                '{endpoint="/predict"}[1m]) '
                '/ rate(edge_http_duration_seconds_count'
                '{endpoint="/predict"}[1m]) * 1000',
                "A", "Mean",
            ),
            target(
                'histogram_quantile(0.95, sum by (le) ('
                'rate(edge_http_duration_seconds_bucket'
                '{endpoint="/predict"}[1m]))) * 1000',
                "B", "P95",
            ),
        ],
        "ms",
    ),
    panel(
        10, "HTTP Error Rate", "timeseries",
        12, 20, 12, 8,
        [
            target(
                '(sum(rate(edge_http_requests_total'
                '{endpoint="/predict",status=~"[45].."}[1m])) '
                'or vector(0)) '
                '/ sum(rate(edge_http_requests_total'
                '{endpoint="/predict"}[1m])) * 100',
                "A", "Errors",
            ),
        ],
        "percent",
    ),
    panel(
        11, "Detected Objects per Second", "timeseries",
        0, 28, 12, 8,
        [
            target(
                "rate(edge_detections_total[1m])",
                "A", "Objects/s",
            ),
        ],
        "ops",
    ),
    panel(
        12, "HTTP Requests by Status", "timeseries",
        12, 28, 12, 8,
        [
            target(
                'sum by (status) (rate(edge_http_requests_total'
                '{endpoint="/predict"}[1m]))',
                "A", "HTTP {{status}}",
            ),
        ],
        "reqps",
    ),
]


panels[0]["fieldConfig"]["defaults"].update({
    "mappings": [
        {
            "type": "value",
            "options": {
                "0": {"text": "DOWN", "color": "red"},
                "1": {"text": "UP", "color": "green"},
            },
        },
    ],
    "thresholds": {
        "mode": "absolute",
        "steps": [
            {"color": "red", "value": None},
            {"color": "green", "value": 1},
        ],
    },
})

for item in panels:
    if item["type"] == "stat":
        item["options"] = {
            "reduceOptions": {
                "calcs": ["lastNotNull"],
                "values": False,
            },
            "colorMode": "value",
            "graphMode": "none",
        }

        for query in item["targets"]:
            query["instant"] = True
            query["range"] = False


dashboard = {
    "uid": "edge-monitoring",
    "title": "Edge Deployment Monitoring",
    "description": (
        "Resource and inference monitoring for SSD MobileNet V2"
    ),
    "tags": ["edge", "tflite", "mlops"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "refresh": "5s",
    "editable": False,
    "time": {
        "from": "now-15m",
        "to": "now",
    },
    "panels": panels,
}


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w") as file:
        json.dump(dashboard, file, indent=2)

    print(f"Dashboard generated: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
