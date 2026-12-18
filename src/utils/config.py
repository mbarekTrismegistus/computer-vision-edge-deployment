from pathlib import Path

import yaml


def load_config(path="params.yaml"):
    with Path(path).open() as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid experiment configuration")

    return config
