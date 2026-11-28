import json
import re


ANSI_PATTERN = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def parse_memory(value):
    value = value.strip()

    units = {
        "GiB": 1024,
        "MiB": 1,
        "KiB": 1 / 1024,
        "B": 1 / 1024**2,
    }

    for unit, multiplier in units.items():
        if value.endswith(unit):
            return float(value[:-len(unit)]) * multiplier

    raise ValueError(f"Unknown memory unit: {value}")


def parse_stats_file(path):
    memory_samples = []
    cpu_samples = []

    previous = None

    with open(path) as file:
        for line in file:
            line = ANSI_PATTERN.sub("", line).strip()

            if not line:
                continue

            try:
                stats = json.loads(line)

                if stats == previous:
                    continue

                memory = parse_memory(
                    stats["MemUsage"].split("/")[0]
                )

                cpu = float(
                    stats["CPUPerc"].rstrip("%")
                )

                memory_samples.append(memory)
                cpu_samples.append(cpu)

                previous = stats

            except (ValueError, KeyError):
                continue

    return memory_samples, cpu_samples
