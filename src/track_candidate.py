import json
from pathlib import Path

from src.tracking import log_experiment
from src.utils.config import load_config


def main():
    candidate_dir = Path("models/candidate")
    output_dir = Path("outputs/candidate")

    model_path = candidate_dir / "model.tflite"
    metadata_path = candidate_dir / "metadata.json"
    metrics_path = output_dir / "metrics.json"

    for path in [
        model_path,
        metadata_path,
        metrics_path,
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    with metadata_path.open() as file:
        metadata = json.load(file)

    with metrics_path.open() as file:
        metrics = json.load(file)

    config = load_config()

    training = config["training"]
    evaluation = config["evaluation"]

    params = {
        "architecture": metadata["architecture"],
        "method": metadata["method"],
        "precision": training["precision"],
        "nms": training["nms"],
        "calibration_size": training["calibration_size"],
        "calibration_seed": training["calibration_seed"],
        "max_detections": training["max_detections"],
        "exporter_commit": metadata["exporter_commit"],
        "evaluation_samples": evaluation["samples"],
        "evaluation_seed": evaluation["seed"],
        "evaluation_threads": evaluation["threads"],
        "warmup_runs": evaluation["warmup_runs"],
        "sha256": metadata["sha256"],
        "runtime_compatible": str(
            metrics["runtime_compatible"]
        ).lower(),
    }

    numeric_metrics = {
        key: value
        for key, value in metrics.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
    }

    log_experiment(
        variant=metadata["name"],
        params=params,
        metrics=numeric_metrics,
        model_path=model_path,
        output_dir=output_dir,
        extra_artifacts=[metadata_path],
        tags={
            "model_format": metadata["format"],
            "precision": training["precision"],
            "nms": training["nms"],
            "pipeline": "dvc",
        },
    )


if __name__ == "__main__":
    main()
