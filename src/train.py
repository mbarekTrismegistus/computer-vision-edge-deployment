import shutil
from pathlib import Path

from src.optimization.export import export_model
from src.optimization.quantization import quantize

from src.utils.config import load_config
from src.utils.artifacts import save_candidate


def main():
    config = load_config()

    experiment = config["experiment"]
    training = config["training"]

    export_dir = Path("models/workspace/export")

    if export_dir.exists():
        shutil.rmtree(export_dir)

    exported_model = export_model(
        model_path=config["model"]["path"],
        output_dir=export_dir,
        exporter_commit=config["exporter"]["commit"],
        nms=training["nms"],
        max_detections=training["max_detections"],
    )

    model, calibration_ids = quantize(
        model_path=exported_model,
        precision=training["precision"],
        calibration_size=training["calibration_size"],
        calibration_seed=training["calibration_seed"],
    )

    save_candidate(
        model,
        metadata={
            "name": experiment["name"],
            "architecture": experiment["architecture"],
            "method": training["method"],
            "parameters": training,
            "exporter_commit": config["exporter"]["commit"],
            "calibration_image_ids": calibration_ids,
        },
    )


if __name__ == "__main__":
    main()
