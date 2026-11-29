import json
import statistics
import subprocess
import time
from pathlib import Path

from edge.benchmark_api import build_body, send_request


IMAGE_PATH = Path("data/raw/val2017/000000000139.jpg")
OUTPUT_PATH = Path("outputs/monitoring")

URL = "http://127.0.0.1:8000/predict?threshold=0.5"

REQUESTS = 300
WARMUP = 5
REPEATS = 3


def percentile(values, p):
    values = sorted(values)
    index = (len(values) - 1) * p / 100

    lower = int(index)
    upper = min(lower + 1, len(values) - 1)

    return values[lower] + (
        values[upper] - values[lower]
    ) * (index - lower)


def benchmark(name, body):
    print(f"\nBenchmarking: {name}")

    for _ in range(WARMUP):
        send_request(URL, body)

    latencies = []
    inference_times = []
    failures = 0

    start = time.perf_counter()

    for index in range(REQUESTS):
        try:
            result, latency = send_request(URL, body)

            latencies.append(latency)
            inference_times.append(result["inference_ms"])

        except Exception as error:
            failures += 1
            print(f"Request failed: {error}")

        if (index + 1) % 50 == 0:
            print(f"{index + 1}/{REQUESTS}")

    duration = time.perf_counter() - start

    if not latencies:
        raise RuntimeError("All requests failed")

    stats = subprocess.check_output(
        [
            "sudo", "docker", "stats",
            "--no-stream",
            "--format", "{{json .}}",
            "edge-detector",
        ],
        text=True,
    ).strip()

    result = {
        "configuration": name,
        "requests": REQUESTS,
        "successful_requests": len(latencies),
        "failed_requests": failures,
        "mean_http_latency_ms": statistics.mean(latencies),
        "p95_http_latency_ms": percentile(latencies, 95),
        "mean_inference_ms": statistics.mean(inference_times),
        "requests_per_second": len(latencies) / duration,
        "duration_seconds": duration,
        "post_benchmark_docker_stats": stats,
    }

    print(json.dumps(result, indent=2))

    return result


def main():
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--configuration",
        required=True,
        choices=[
            "baseline",
            "instrumented",
            "monitored",
        ],
    )

    args = parser.parse_args()

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    body = build_body(IMAGE_PATH)

    results = [
        benchmark(args.configuration, body)
        for _ in range(REPEATS)
    ]

    metrics = [
        "mean_http_latency_ms",
        "p95_http_latency_ms",
        "mean_inference_ms",
        "requests_per_second",
    ]

    summary = {
        "configuration": args.configuration,
        "repeats": REPEATS,
        "requests_per_repeat": REQUESTS,
        "runs": results,
        "summary": {
            metric: {
                "mean": statistics.mean(
                    run[metric] for run in results
                ),
                "std": statistics.stdev(
                    run[metric] for run in results
                ),
            }
            for metric in metrics
        },
    }

    output = OUTPUT_PATH / f"{args.configuration}.json"

    output.write_text(json.dumps(summary, indent=2))

    print(f"\nResults saved to {output}")


if __name__ == "__main__":
    main()
