import json
import statistics
from pathlib import Path

from edge.docker_stats import parse_stats_file


OUTPUT_PATH = Path("outputs/docker")


def main():
    summary_path = OUTPUT_PATH / "summary.json"

    with open(summary_path) as file:
        results = json.load(file)

    for metrics in results:
        name = metrics["name"]

        stats_path = OUTPUT_PATH / f"{name}_stats.jsonl"

        if not stats_path.exists():
            print(f"Missing statistics for {name}")
            continue

        memory_samples, cpu_samples = parse_stats_file(
            stats_path
        )

        if not memory_samples:
            print(f"No valid samples for {name}")
            continue

        metrics.update({
            "mean_memory_mb": statistics.mean(memory_samples),
            "max_sampled_memory_mb": max(memory_samples),
            "mean_cpu_percent": statistics.mean(cpu_samples),
            "resource_samples": len(memory_samples),
        })

        output_file = OUTPUT_PATH / f"{name}.json"

        with open(output_file, "w") as file:
            json.dump(metrics, file, indent=2)

        print(f"\nProfile: {name}")
        print(f"Samples: {len(memory_samples)}")
        print(f"Mean RAM: {metrics['mean_memory_mb']:.2f} MiB")
        print(f"Max RAM: {metrics['max_sampled_memory_mb']:.2f} MiB")
        print(f"Mean CPU: {metrics['mean_cpu_percent']:.2f}%")

    with open(summary_path, "w") as file:
        json.dump(results, file, indent=2)

    print("\nBenchmark results successfully recovered.")


if __name__ == "__main__":
    main()
