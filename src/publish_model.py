
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from mlflow import MlflowClient


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT / "deployment" / "model_repository"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000",
)

MODEL_NAME = os.getenv(
    "MLFLOW_REGISTERED_MODEL_NAME",
    "ssd-mobilenet-v2-edge",
)

MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "champion")

ARTIFACT_PATH = os.getenv(
    "MLFLOW_MODEL_ARTIFACT_PATH",
    "model/model.tflite",
)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def publish():
    client = MlflowClient(tracking_uri=TRACKING_URI)

    print(f"Connecting to MLflow: {TRACKING_URI}", flush=True)

    model_version = client.get_model_version_by_alias(
        MODEL_NAME,
        MODEL_ALIAS,
    )

    version = str(model_version.version)

    print(
        f"Found champion: {MODEL_NAME}, version {version}",
        flush=True,
    )

    REPOSITORY.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=REPOSITORY) as temporary_dir:
        artifact = client.download_artifacts(
            run_id=model_version.run_id,
            path=ARTIFACT_PATH,
            dst_path=temporary_dir,
        )

        artifact = Path(artifact)

        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise RuntimeError("MLflow artifact is missing or empty")

        version_directory = REPOSITORY / "versions" / version
        version_directory.mkdir(parents=True, exist_ok=True)

        model_path = version_directory / "model.tflite"
        temporary_model = version_directory / "model.tflite.tmp"

        shutil.copyfile(artifact, temporary_model)
        os.replace(temporary_model, model_path)

        checksum = sha256_file(model_path)
        size_bytes = model_path.stat().st_size

        manifest = {
            "version": version,
            "format": "tflite",
            "model_path": f"versions/{version}/model.tflite",
            "sha256": checksum,
            "size_bytes": size_bytes,
        }

        temporary_manifest = REPOSITORY / "manifest.json.tmp"
        manifest_path = REPOSITORY / "manifest.json"

        temporary_manifest.write_text(
            json.dumps(manifest, indent=2)
        )

        os.replace(temporary_manifest, manifest_path)

    print("Model published successfully.", flush=True)
    print(f"Version: {version}", flush=True)
    print(f"Size: {size_bytes} bytes", flush=True)
    print(f"SHA-256: {checksum}", flush=True)
    print(f"Repository: {REPOSITORY}", flush=True)


if __name__ == "__main__":
    publish()

