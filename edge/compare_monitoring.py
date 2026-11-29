import json
from pathlib import Path


PATH = Path("outputs/monitoring")

CONFIGURATIONS = [
    "baseline",
    "instrumented",
    "monitored",
]

results = {
    name: json.loads(
        (PATH / f"{name}.json").read_text()
    )["summary"]
    for name in CONFIGURATIONS
}

baseline = results["baseline"]["mean_http_latency_ms"]["mean"]

print(
    f"{'Configuration':<18}"
    f"{'Mean (ms)':>12}"
    f"{'P95 (ms)':>12}"
    f"{'Req/s':>12}"
    f"{'Overhead':>12}"
)

print("-" * 66)

for name, metrics in results.items():
    latency = metrics["mean_http_latency_ms"]["mean"]
    p95 = metrics["p95_http_latency_ms"]["mean"]
    throughput = metrics["requests_per_second"]["mean"]

    overhead = (latency - baseline) / baseline * 100

    print(
        f"{name:<18}"
        f"{latency:>12.2f}"
        f"{p95:>12.2f}"
        f"{throughput:>12.2f}"
        f"{overhead:>11.2f}%"
    )
