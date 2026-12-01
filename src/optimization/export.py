import os
import subprocess
import sys
from pathlib import Path


def export_model(
    model_path,
    output_dir,
    exporter_commit,
    nms="fast",
    max_detections=100,
):
    model_path = Path(model_path).resolve()
    output_dir = Path(output_dir).resolve()

    exporter_root = Path(
        os.environ.get(
            "TF_MODELS_PATH",
            str(Path.home() / "ssd-export/models"),
        )
    ).expanduser().resolve()

    research_path = exporter_root / "research"

    exporter_script = (
        research_path
        / "object_detection"
        / "export_tflite_graph_tf2.py"
    )

    if not exporter_script.exists():
        raise FileNotFoundError(exporter_script)

    actual_commit = subprocess.check_output(
        ["git", "-C", str(exporter_root), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    if actual_commit != exporter_commit:
        raise RuntimeError(
            f"Unexpected exporter commit: {actual_commit}. "
            f"Expected: {exporter_commit}"
        )

    if nms not in {"fast", "regular"}:
        raise ValueError(f"Unsupported NMS mode: {nms}")

    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()

    env["TF_USE_LEGACY_KERAS"] = "1"

    env["PYTHONPATH"] = os.pathsep.join(
        filter(
            None,
            [
                str(research_path),
                env.get("PYTHONPATH"),
            ],
        )
    )

    command = [
        sys.executable,
        str(exporter_script),
        f"--pipeline_config_path={model_path / 'pipeline.config'}",
        f"--trained_checkpoint_dir={model_path / 'checkpoint'}",
        f"--output_directory={output_dir}",
        f"--max_detections={max_detections}",
        f"--ssd_use_regular_nms={'true' if nms == 'regular' else 'false'}",
    ]

    print(f"Exporting SSD model with {nms} NMS...")

    subprocess.run(command, env=env, check=True)

    saved_model = output_dir / "saved_model"

    if not (saved_model / "saved_model.pb").exists():
        raise RuntimeError("SSD export did not produce a SavedModel")

    return saved_model
