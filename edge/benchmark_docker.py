import json
import statistics
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from edge.benchmark_api import build_body, send_request
from edge.docker_stats import parse_memory, parse_stats_file


IMAGE = "edge-detector:1.0.0"
CONTAINER = "edge-benchmark"
URL = "http://127.0.0.1:8001"
IMAGE_PATH = Path("data/raw/val2017/000000000139.jpg")
OUTPUT_PATH = Path("outputs/docker")

REQUESTS = 100
WARMUP_RUNS = 5

PROFILES = [
    {
        "name": "unrestricted",
        "cpus": None,
        "memory": None,
        "threads": 2,
    },
    {
        "name": "highly_constrained",
        "cpus": 1,
        "memory": 128,
        "threads": 1,
    },
    {
        "name": "low_resource",
        "cpus": 1,
        "memory": 256,
        "threads": 1,
    },
    {
        "name": "standard_edge",
        "cpus": 2,
        "memory": 256,
        "threads": 2,
    },
    {
        "name": "high_performance",
        "cpus": 4,
        "memory": 512,
        "threads": 2,
    },
]


def docker(*args, check=True):
    return subprocess.run(
        ["sudo", "docker", *args],
        capture_output=True,
        text=True,
        check=check,
    ).stdout.strip()


def remove_container():
    docker("rm", "-f", CONTAINER, check=False)


def start_container(profile):
    remove_container()

    args = [
        "run", "-d",
        "--name", CONTAINER,
        "-p", "127.0.0.1:8001:8000",
        "-e", f"NUM_THREADS={profile['threads']}",
    ]

    if profile["cpus"] is not None:
        args.extend([
            "--cpus", str(profile["cpus"])
        ])

    if profile["memory"] is not None:
        memory = f"{profile['memory']}m"

        args.extend([
            "--memory", memory,
            "--memory-swap", memory,
        ])

    args.append(IMAGE)

    docker(*args)


def wait_until_ready():
    for _ in range(60):
        try:
            with urlopen(
                f"{URL}/health", timeout=2
            ) as response:
                result = json.loads(response.read())

                if result["model_loaded"]:
                    return

        except Exception:
            time.sleep(1)

    raise RuntimeError("Container failed to become ready")


def get_stats():
    output = docker(
        "stats",
        "--no-stream",
        "--format", "{{json .}}",
        CONTAINER,
    )

    stats = json.loads(output)

    return {
        "cpu_percent": float(
            stats["CPUPerc"].rstrip("%")
        ),
        "memory_mb": parse_memory(
            stats["MemUsage"].split("/")[0]
        ),
    }


def stop_stats(process):
    if process is None:
        return

    if process.poll() is None:
        process.terminate()

        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def benchmark(profile):
    print(f"\nTesting profile: {profile['name']}")

    start_container(profile)

    stats_process = None

    try:
        wait_until_ready()

        idle_stats = get_stats()

        body = build_body(IMAGE_PATH)
        predict_url = f"{URL}/predict?threshold=0.5"

        for _ in range(WARMUP_RUNS):
            send_request(predict_url, body)

        stats_file = (
            OUTPUT_PATH / f"{profile['name']}_stats.jsonl"
        )

        latencies = []
        inference_times = []
        failures = 0

        with open(stats_file, "w") as file:
            stats_process = subprocess.Popen(
                [
                    "sudo", "docker", "stats",
                    "--format", "{{json .}}",
                    CONTAINER,
                ],
                stdout=file,
                stderr=subprocess.DEVNULL,
            )

            start = time.perf_counter()

            try:
                for index in range(REQUESTS):
                    try:
                        result, latency = send_request(
                            predict_url, body
                        )

                        latencies.append(latency)

                        inference_times.append(
                            result["inference_ms"]
                        )

                    except Exception as error:
                        failures += 1
                        print(f"Request failed: {error}")

                    if (index + 1) % 10 == 0:
                        print(f"{index + 1}/{REQUESTS}")

                duration = time.perf_counter() - start

            finally:
                stop_stats(stats_process)
                stats_process = None

        memory_samples, cpu_samples = parse_stats_file(
            stats_file
        )

        if not memory_samples:
            print("WARNING: No valid resource samples")

        state = json.loads(
            docker(
                "inspect",
                "--format", "{{json .State}}",
                CONTAINER,
            )
        )

        metrics = {
            **profile,
            "total_requests": REQUESTS,
            "successful_requests": len(latencies),
            "failed_requests": failures,
            "success_rate_percent": (
                len(latencies) / REQUESTS * 100
            ),
            "mean_http_latency_ms": (
                statistics.mean(latencies)
                if latencies else None
            ),
            "p95_latency_ms": (
                float(np.percentile(latencies, 95))
                if latencies else None
            ),
            "p99_latency_ms": (
                float(np.percentile(latencies, 99))
                if latencies else None
            ),
            "mean_inference_ms": (
                statistics.mean(inference_times)
                if inference_times else None
            ),
            "requests_per_second": (
                len(latencies) / duration
            ),
            "idle_memory_mb": idle_stats["memory_mb"],
            "mean_memory_mb": (
                statistics.mean(memory_samples)
                if memory_samples else None
            ),
            "max_sampled_memory_mb": (
                max(memory_samples)
                if memory_samples else None
            ),
            "mean_cpu_percent": (
                statistics.mean(cpu_samples)
                if cpu_samples else None
            ),
            "resource_samples": len(memory_samples),
            "oom_killed": state["OOMKilled"],
            "container_running": state["Running"],
            "duration_seconds": duration,
        }

        return metrics

    finally:
        stop_stats(stats_process)
        remove_container()


def main():
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    results = []

    for profile in PROFILES:
        try:
            metrics = benchmark(profile)

        except Exception as error:
            metrics = {
                **profile,
                "error": str(error),
            }

            remove_container()

        results.append(metrics)

        print(json.dumps(metrics, indent=2))

        output_file = (
            OUTPUT_PATH / f"{profile['name']}.json"
        )

        with open(output_file, "w") as file:
            json.dump(metrics, file, indent=2)

    with open(OUTPUT_PATH / "summary.json", "w") as file:
        json.dump(results, file, indent=2)

    print("\nAll benchmarks completed.")
    print(f"Results saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
