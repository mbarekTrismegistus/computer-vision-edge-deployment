
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from mlflow import MlflowClient


ROOT = Path(__file__).resolve().parents[1]

ACTIVE_DIR = ROOT / "deployment" / "active"
ACTIVE_MODEL = ACTIVE_DIR / "model.tflite"
PREVIOUS_MODEL = ACTIVE_DIR / "previous.tflite"

REPOSITORY = ROOT / "deployment" / "model_repository"

MLFLOW_TRACKING_URI = os.getenv(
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

DEVICES = ["pi-01", "pi-02", "pi-03", "pi-04", "pi-05"]


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_version(version):
    version = str(version)

    if not re.fullmatch(r"[A-Za-z0-9._-]+", version):
        raise ValueError("Invalid model version")

    return version


def publish_locally(source, version, checksum):
    """Publish a copy of the downloaded model into the local HTTP registry."""

    REPOSITORY.mkdir(parents=True, exist_ok=True)

    version_directory = REPOSITORY / "versions" / version
    version_directory.mkdir(parents=True, exist_ok=True)

    model_path = version_directory / "model.tflite"
    temporary_model = version_directory / "model.tflite.tmp"

    try:
        shutil.copyfile(source, temporary_model)
        os.chmod(temporary_model, 0o644)

        if sha256_file(temporary_model) != checksum:
            raise RuntimeError("Local registry copy checksum mismatch")

        os.replace(temporary_model, model_path)

    finally:
        temporary_model.unlink(missing_ok=True)

    manifest = {
        "version": version,
        "format": "tflite",
        "model_path": f"versions/{version}/model.tflite",
        "sha256": checksum,
        "size_bytes": model_path.stat().st_size,
    }

    temporary_manifest = REPOSITORY / "manifest.json.tmp"
    manifest_path = REPOSITORY / "manifest.json"

    try:
        temporary_manifest.write_text(json.dumps(manifest, indent=2))
        os.chmod(temporary_manifest, 0o644)
        os.replace(temporary_manifest, manifest_path)
    finally:
        temporary_manifest.unlink(missing_ok=True)

    print(
        f"Model version {version} published to local registry.",
        flush=True,
    )


def download_champion(client, model_version, destination):
    """Download the champion artifact directly from VPS MLflow."""

    artifact = client.download_artifacts(
        run_id=model_version.run_id,
        path=ARTIFACT_PATH,
        dst_path=str(destination.parent),
    )

    artifact = Path(artifact)

    if not artifact.is_file() or artifact.stat().st_size == 0:
        raise RuntimeError("MLflow model artifact is missing or empty")

    if artifact.resolve() != destination.resolve():
        shutil.copyfile(artifact, destination)

    return destination


def restart_fleet():
    for device in DEVICES:
        subprocess.run(
            ["docker", "restart", device],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )


def wait_for_health(timeout=90):
    deadline = time.monotonic() + timeout
    unhealthy = set(DEVICES)

    probe = (
        "import json,urllib.request; "
        "print(json.dumps(json.load("
        "urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
        ")))"
    )

    while time.monotonic() < deadline:
        for device in list(unhealthy):
            try:
                result = subprocess.run(
                    ["docker", "exec", device, "python", "-c", probe],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=8,
                )

                health = json.loads(result.stdout)

                if health.get("model_loaded") is True:
                    unhealthy.remove(device)

            except Exception:
                pass

        if not unhealthy:
            return

        time.sleep(3)

    raise RuntimeError(
        "Unhealthy devices: " + ", ".join(sorted(unhealthy))
    )


def rollback():
    if not PREVIOUS_MODEL.is_file():
        raise RuntimeError("No previous model is available for rollback")

    ACTIVE_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        dir=ACTIVE_DIR,
        suffix=".tflite",
        delete=False,
    ) as file:
        temporary = Path(file.name)

    try:
        shutil.copyfile(PREVIOUS_MODEL, temporary)
        os.chmod(temporary, 0o644)
        os.replace(temporary, ACTIVE_MODEL)
    finally:
        temporary.unlink(missing_ok=True)

    print("Previous model restored. Restarting fleet...", flush=True)

    restart_fleet()
    wait_for_health()

    print("Rollback completed successfully.", flush=True)


def update():
    ACTIVE_DIR.mkdir(parents=True, exist_ok=True)

    client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

    print(
        f"Checking MLflow champion at {MLFLOW_TRACKING_URI}",
        flush=True,
    )

    champion = client.get_model_version_by_alias(
        MODEL_NAME,
        MODEL_ALIAS,
    )

    version = validate_version(champion.version)

    print(f"Current champion version: {version}", flush=True)

    # Download only once, directly from MLflow.
    with tempfile.TemporaryDirectory(dir=ACTIVE_DIR) as temporary_dir:
        downloaded = Path(temporary_dir) / "model.tflite"

        download_champion(client, champion, downloaded)

        checksum = sha256_file(downloaded)
        size_bytes = downloaded.stat().st_size

        if size_bytes <= 0:
            raise RuntimeError("Downloaded model is empty")

        if ACTIVE_MODEL.is_file() and sha256_file(ACTIVE_MODEL) == checksum:
            print(
                f"Model version {version} is already deployed. No update needed.",
                flush=True,
            )

            # Ensure the local registry also has the current champion.
            local_model = (
                REPOSITORY / "versions" / version / "model.tflite"
            )

            if not local_model.is_file() or sha256_file(local_model) != checksum:
                publish_locally(downloaded, version, checksum)

            return

        # Preserve the previous working model.
        if ACTIVE_MODEL.is_file():
            shutil.copy2(ACTIVE_MODEL, PREVIOUS_MODEL)
            os.chmod(PREVIOUS_MODEL, 0o644)

        # Publish the same downloaded artifact locally.
        publish_locally(downloaded, version, checksum)

        try:
            # Deploy the original download, not another HTTP download.
            temporary_active = ACTIVE_DIR / "model.tflite.tmp"

            shutil.copyfile(downloaded, temporary_active)
            os.chmod(temporary_active, 0o644)
            os.replace(temporary_active, ACTIVE_MODEL)

            print(
                f"Model version {version} downloaded and verified.",
                flush=True,
            )

            print("Restarting edge devices...", flush=True)

            restart_fleet()
            wait_for_health()

        except Exception:
            print("Deployment failed. Attempting rollback...", flush=True)

            if PREVIOUS_MODEL.is_file():
                rollback()

            raise

        finally:
            (ACTIVE_DIR / "model.tflite.tmp").unlink(missing_ok=True)

    print(
        f"Fleet successfully updated to model version {version}.",
        flush=True,
    )


def watch(interval):
    print(
        f"Model updater started. Checking MLflow every {interval} seconds.",
        flush=True,
    )

    while True:
        try:
            update()
        except Exception as error:
            print(f"Update check failed: {error}", flush=True)

        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=int, default=60)

    args = parser.parse_args()

    if args.interval < 10:
        parser.error("--interval must be at least 10 seconds")

    if args.rollback:
        rollback()
    elif args.watch:
        watch(args.interval)
    else:
        update()


if __name__ == "__main__":
    main()

