import json
from pathlib import Path


OUTPUT_PATH = (
    Path(__file__).resolve().parent
    / "dashboards"
    / "fleet-monitoring.json"
)

DATASOURCE = {
    "type": "prometheus",
    "uid": "prometheus",
}

FLEET = 'job="edge-detector",device_id!=""'

DEVICE = (
    'job="edge-detector",'
    'device_id=~"$device",device_id!=""'
)


def target(query, ref_id="A", legend="", instant=False):
    return {
        "datasource": DATASOURCE,
        "expr": query,
        "refId": ref_id,
        "legendFormat": legend,
        "instant": instant,
        "range": not instant,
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
    description="",
):
    return {
        "id": panel_id,
        "title": title,
        "description": description,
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
                "color": {
                    "mode": "palette-classic",
                },
            },
            "overrides": [],
        },
        "options": {},
    }


def stat(panel_id, title, x, query, unit="none"):
    item = panel(
        panel_id, title, "stat",
        x, 0, 6, 4,
        [target(query, instant=True)],
        unit,
    )

    item["options"] = {
        "reduceOptions": {
            "calcs": ["lastNotNull"],
            "values": False,
        },
        "colorMode": "value",
        "graphMode": "none",
    }

    return item


def memory_ratio():
    parts = []

    for limit in [128, 256, 512]:
        parts.append(
            f'process_resident_memory_bytes'
            f'{{{DEVICE},memory_limit_mib="{limit}"}}'
            f' / ({limit} * 1024 * 1024) * 100'
        )

    return " or ".join(f"({p})" for p in parts)


def cpu_ratio():
    parts = []

    for limit in [1, 2, 4]:
        parts.append(
            f'rate(process_cpu_seconds_total'
            f'{{{DEVICE},cpu_limit="{limit}"}}[1m])'
            f' / {limit} * 100'
        )

    return " or ".join(f"({p})" for p in parts)


panels = [
    stat(
        1,
        "Registered Devices",
        0,
        f"count(up{{{FLEET}}}) or vector(0)",
    ),
    stat(
        2,
        "Online Devices",
        6,
        f"sum(up{{{FLEET}}}) or vector(0)",
    ),
    stat(
        3,
        "Offline Devices",
        12,
        f"count(up{{{FLEET}}} == 0) or vector(0)",
    ),
    stat(
        4,
        "Fleet Throughput",
        18,
        f"sum(rate(edge_predictions_total"
        f"{{{FLEET}}}[1m])) or vector(0)",
        "reqps",
    ),
    panel(
        5,
        "Device Availability",
        "stat",
        0, 4, 24, 4,
        [
            target(
                f"up{{{DEVICE}}}",
                legend="{{device_id}}",
                instant=True,
            ),
        ],
    ),
    panel(
        6,
        "Inference Throughput per Device",
        "timeseries",
        0, 8, 12, 8,
        [
            target(
                f"rate(edge_predictions_total"
                f"{{{DEVICE}}}[1m])",
                legend="{{device_id}}",
            ),
        ],
        "reqps",
    ),
    panel(
        7,
        "Mean Inference Latency",
        "timeseries",
        12, 8, 12, 8,
        [
            target(
                f"rate(edge_inference_duration_seconds_sum"
                f"{{{DEVICE}}}[1m]) / "
                f"rate(edge_inference_duration_seconds_count"
                f"{{{DEVICE}}}[1m]) * 1000",
                legend="{{device_id}}",
            ),
        ],
        "ms",
    ),
    panel(
        8,
        "P95 Inference Latency",
        "timeseries",
        0, 16, 12, 8,
        [
            target(
                "histogram_quantile(0.95, "
                "sum by (device_id, le) ("
                f"rate(edge_inference_duration_seconds_bucket"
                f"{{{DEVICE}}}[1m]))) * 1000",
                legend="{{device_id}}",
            ),
        ],
        "ms",
    ),
    panel(
        9,
        "Mean HTTP Latency",
        "timeseries",
        12, 16, 12, 8,
        [
            target(
                f'rate(edge_http_duration_seconds_sum'
                f'{{{DEVICE},endpoint="/predict"}}[1m]) / '
                f'rate(edge_http_duration_seconds_count'
                f'{{{DEVICE},endpoint="/predict"}}[1m])'
                f' * 1000',
                legend="{{device_id}}",
            ),
        ],
        "ms",
    ),
    panel(
        10,
        "Process Memory Usage",
        "timeseries",
        0, 24, 12, 8,
        [
            target(
                f"process_resident_memory_bytes"
                f"{{{DEVICE}}}",
                legend="{{device_id}}",
            ),
        ],
        "bytes",
    ),
    panel(
        11,
        "Memory Quota Utilization",
        "timeseries",
        12, 24, 12, 8,
        [
            target(
                memory_ratio(),
                legend="{{device_id}}",
            ),
        ],
        "percent",
        "Process RSS as a percentage of the container memory limit.",
    ),
    panel(
        12,
        "Process CPU Usage",
        "timeseries",
        0, 32, 12, 8,
        [
            target(
                f"rate(process_cpu_seconds_total"
                f"{{{DEVICE}}}[1m]) * 100",
                legend="{{device_id}}",
            ),
        ],
        "percent",
        "100% represents one fully utilized CPU core.",
    ),
    panel(
        13,
        "CPU Quota Utilization",
        "timeseries",
        12, 32, 12, 8,
        [
            target(
                cpu_ratio(),
                legend="{{device_id}}",
            ),
        ],
        "percent",
        "CPU usage normalized by each device's CPU quota.",
    ),
    panel(
        14,
        "HTTP Error Rate per Device",
        "timeseries",
        0, 40, 12, 8,
        [
            target(
                "("
                "sum by (device_id) ("
                f'rate(edge_http_requests_total'
                f'{{{DEVICE},endpoint="/predict",'
                f'status=~"[45].."}}[1m])) '
                "or "
                "0 * sum by (device_id) ("
                f'rate(edge_http_requests_total'
                f'{{{DEVICE},endpoint="/predict"}}[1m]))'
                ") / "
                "sum by (device_id) ("
                f'rate(edge_http_requests_total'
                f'{{{DEVICE},endpoint="/predict"}}[1m]))'
                " * 100",
                legend="{{device_id}}",
            ),
        ],
        "percent",
    ),
    panel(
        15,
        "Detected Objects per Second",
        "timeseries",
        12, 40, 12, 8,
        [
            target(
                f"rate(edge_detections_total"
                f"{{{DEVICE}}}[1m])",
                legend="{{device_id}}",
            ),
        ],
        "ops",
    ),
    panel(
        16,
        "Model Loaded",
        "stat",
        0, 48, 12, 5,
        [
            target(
                f"edge_model_loaded{{{DEVICE}}}"
                f" and on (device_id) "
                f"(up{{{DEVICE}}} == 1)",
                legend="{{device_id}}",
                instant=True,
            ),
        ],
    ),
    panel(
        17,
        "Model Size per Device",
        "stat",
        12, 48, 12, 5,
        [
            target(
                f"edge_model_size_bytes{{{DEVICE}}}",
                legend="{{device_id}}",
                instant=True,
            ),
        ],
        "bytes",
    ),
    panel(
        18,
        "Active Fleet Alerts",
        "table",
        0, 53, 24, 8,
        [
            target(
                'ALERTS{alertstate="firing",'
                'device_id=~"$device",device_id!=""}',
                instant=True,
            ),
        ],
    ),
]


def configure_status(item, healthy_text, unhealthy_text):
    item["fieldConfig"]["defaults"].update({
        "color": {
            "mode": "thresholds",
        },
        "mappings": [
            {
                "type": "value",
                "options": {
                    "0": {
                        "text": unhealthy_text,
                        "color": "red",
                    },
                    "1": {
                        "text": healthy_text,
                        "color": "green",
                    },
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

    item["options"] = {
        "reduceOptions": {
            "calcs": ["lastNotNull"],
            "values": False,
        },
        "colorMode": "background",
        "graphMode": "none",
        "textMode": "value_and_name",
    }


configure_status(panels[4], "ONLINE", "OFFLINE")
configure_status(panels[15], "LOADED", "NOT LOADED")


for item in panels:
    if item["type"] == "timeseries":
        item["fieldConfig"]["defaults"]["custom"] = {
            "drawStyle": "line",
            "lineWidth": 2,
            "fillOpacity": 8,
            "showPoints": "never",
            "spanNulls": False,
        }

        item["options"] = {
            "legend": {
                "displayMode": "table",
                "placement": "bottom",
                "calcs": ["lastNotNull", "mean", "max"],
            },
            "tooltip": {
                "mode": "multi",
                "sort": "desc",
            },
        }


panels[2]["fieldConfig"]["defaults"].update({
    "color": {
        "mode": "thresholds",
    },
    "thresholds": {
        "mode": "absolute",
        "steps": [
            {"color": "green", "value": None},
            {"color": "red", "value": 1},
        ],
    },
})


panels[17]["targets"][0]["format"] = "table"

panels[17]["transformations"] = [
    {
        "id": "organize",
        "options": {
            "excludeByName": {
                "Time": True,
                "Value": True,
                "__name__": True,
                "job": True,
                "instance": True,
                "alertstate": True,
                "cpu_limit": True,
                "memory_limit_mib": True,
            },
            "renameByName": {
                "alertname": "Alert",
                "device_id": "Device",
                "severity": "Severity",
            },
        },
    },
]


dashboard = {
    "uid": "fleet-monitoring",
    "title": "Raspberry Pi Fleet Monitoring",
    "description": (
        "Centralized monitoring of simulated "
        "resource-constrained edge devices"
    ),
    "tags": ["edge", "fleet", "raspberry-pi", "mlops"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "refresh": "5s",
    "editable": False,
    "time": {
        "from": "now-15m",
        "to": "now",
    },
    "templating": {
        "list": [
            {
                "name": "device",
                "label": "Raspberry Pi",
                "type": "query",
                "datasource": DATASOURCE,
                "definition": (
                    'label_values(up{job="edge-detector",'
                    'device_id!=""}, device_id)'
                ),
                "query": {
                    "query": (
                        'label_values(up{job="edge-detector",'
                        'device_id!=""}, device_id)'
                    ),
                    "refId": "DeviceVariableQuery",
                },
                "refresh": 2,
                "multi": True,
                "includeAll": True,
                "allValue": ".*",
                "current": {
                    "text": "All",
                    "value": "$__all",
                },
                "options": [],
            },
        ],
    },
    "panels": panels,
}


def main():
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(dashboard, indent=2)
    )

    print(f"Dashboard generated: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
