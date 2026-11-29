import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from edge.benchmark_api import build_body, send_request


DATA_PATH = Path("data/raw/val2017")

DEVICES = {
    "pi-01": 8001,
    "pi-02": 8002,
    "pi-03": 8003,
    "pi-04": 8004,
    "pi-05": 8005,
}


def simulate_device(
    device_id,
    port,
    images,
    duration,
    fps,
    seed,
):
    rng = random.Random(seed)

    url = (
        f"http://127.0.0.1:{port}"
        "/predict?threshold=0.5"
    )

    interval = 1 / fps
    deadline = time.monotonic() + duration

    successful = 0
    failed = 0
    latencies = []

    print(f"[{device_id}] Started")

    while time.monotonic() < deadline:
        start = time.monotonic()

        try:
            image = rng.choice(images)
            body = build_body(image)

            result, latency = send_request(url, body)

            successful += 1
            latencies.append(latency)

            if successful % 20 == 0:
                print(
                    f"[{device_id}] "
                    f"Predictions: {successful} | "
                    f"Latency: {latency:.2f} ms | "
                    f"Objects: {result['count']}"
                )

        except Exception as error:
            failed += 1
            print(f"[{device_id}] Error: {error}")

        elapsed = time.monotonic() - start
        remaining = deadline - time.monotonic()

        time.sleep(
            max(0, min(interval - elapsed, remaining))
        )

    return {
        "device_id": device_id,
        "successful": successful,
        "failed": failed,
        "mean_latency_ms": (
            sum(latencies) / len(latencies)
            if latencies else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--duration",
        type=int,
        default=120,
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=2,
    )

    args = parser.parse_args()

    if args.duration <= 0 or args.fps <= 0:
        parser.error("Duration and FPS must be positive")

    images = sorted(DATA_PATH.glob("*.jpg"))

    if not images:
        raise RuntimeError("No COCO images found")

    with ThreadPoolExecutor(
        max_workers=len(DEVICES)
    ) as executor:

        futures = [
            executor.submit(
                simulate_device,
                device_id,
                port,
                images,
                args.duration,
                args.fps,
                42 + index,
            )
            for index, (device_id, port)
            in enumerate(DEVICES.items())
        ]

        results = [
            future.result()
            for future in futures
        ]

    print("\nFleet simulation completed")

    for result in results:
        print(result)


if __name__ == "__main__":
    main()
