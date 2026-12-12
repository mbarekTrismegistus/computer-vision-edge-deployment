
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.tracking import TRACKING_URI, EXPERIMENT_NAME
from src.utils.config import load_config


REGISTERED_MODEL_NAME = "ssd-mobilenet-v2-edge"
DEPLOYMENT_VARIANT = "official_int8_fast"


def get_latest_candidate(client):
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        raise RuntimeError("MLflow experiment not found")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"params.variant = '{DEPLOYMENT_VARIANT}' "
            "AND attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )

    if not runs:
        raise RuntimeError("No deployment candidate run found")

    return runs[0]


def get_champion(client):
    try:
        client.get_registered_model(REGISTERED_MODEL_NAME)
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise

    try:
        return client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            "champion",
        )
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise


def is_unchanged(candidate, champion_run):
    candidate_sha = candidate.data.params.get("sha256")
    champion_sha = champion_run.data.params.get("sha256")

    if candidate_sha is None or champion_sha is None:
        raise RuntimeError(
            "Cannot compare candidate and champion: "
            "missing SHA-256 metadata"
        )

    return candidate_sha == champion_sha


def check_quality_gate(run, champion_run, thresholds):
    reasons = []

    metrics = run.data.metrics
    params = run.data.params

    candidate_map = metrics.get("map_50_95")
    candidate_latency = metrics.get("mean_latency_ms")
    candidate_size = metrics.get("model_size_mb")

    if candidate_map is None:
        reasons.append("Missing map_50_95 metric")

    if candidate_latency is None or candidate_latency <= 0:
        reasons.append("Missing or invalid mean_latency_ms")

    if candidate_size is None:
        reasons.append("Missing model_size_mb")

    if params.get("runtime_compatible") != "true":
        reasons.append("Candidate is not runtime compatible")

    if params.get("sha256") is None:
        reasons.append("Missing candidate SHA-256")

    if reasons:
        return reasons

    if candidate_map < thresholds["min_map"]:
        reasons.append(
            f"mAP {candidate_map:.4f} is below "
            f"minimum {thresholds['min_map']:.4f}"
        )

    if candidate_size > thresholds["max_model_size_mb"]:
        reasons.append(
            f"Model size {candidate_size:.2f} MB exceeds "
            f"maximum {thresholds['max_model_size_mb']:.2f} MB"
        )

    if champion_run is not None:
        champion_map = champion_run.data.metrics.get("map_50_95")
        champion_latency = champion_run.data.metrics.get(
            "mean_latency_ms"
        )

        if champion_map is None or champion_map <= 0:
            reasons.append(
                "Current champion is missing valid mAP metrics"
            )

        if champion_latency is None or champion_latency <= 0:
            reasons.append(
                "Current champion is missing valid latency metrics"
            )

        if champion_map is not None and champion_map > 0:
            accuracy_retention = candidate_map / champion_map

            if accuracy_retention < thresholds[
                "min_accuracy_retention"
            ]:
                reasons.append(
                    f"Accuracy retention {accuracy_retention:.4f} "
                    f"is below minimum "
                    f"{thresholds['min_accuracy_retention']:.4f}"
                )

        if champion_latency is not None and champion_latency > 0:
            latency_improvement = (
                champion_latency - candidate_latency
            ) / champion_latency

            if latency_improvement < thresholds[
                "min_latency_improvement"
            ]:
                reasons.append(
                    f"Latency improvement {latency_improvement:.2%} "
                    f"is below minimum "
                    f"{thresholds['min_latency_improvement']:.2%}"
                )

    return reasons


def register_model():
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    config = load_config()
    thresholds = config["quality_gate"]

    run = get_latest_candidate(client)
    champion = get_champion(client)

    print(f"Candidate run: {run.info.run_id}")

    champion_run = None

    if champion is not None:
        print(f"Current champion version: {champion.version}")
        champion_run = client.get_run(champion.run_id)

        if is_unchanged(run, champion_run):
            candidate_latency = run.data.metrics.get(
                "mean_latency_ms"
            )
            champion_latency = champion_run.data.metrics.get(
                "mean_latency_ms"
            )

            print("\nQUALITY GATE: UNCHANGED")
            print("Candidate SHA-256 matches the current champion.")
            print("Reproducible training produced the same artifact.")

            if (
                candidate_latency is not None
                and champion_latency is not None
                and champion_latency > 0
            ):
                difference = (
                    champion_latency - candidate_latency
                ) / champion_latency

                print(
                    f"Latency difference (informational): "
                    f"{difference:.2%}"
                )

            print(f"Champion version: {champion.version}")
            print("Registration skipped.")
            print("Deployment skipped.")
            return

    else:
        print("No champion exists. Applying initial quality checks.")

    reasons = check_quality_gate(
        run,
        champion_run,
        thresholds,
    )

    if reasons:
        print("\nQUALITY GATE: REJECTED")

        for reason in reasons:
            print(f"- {reason}")

        raise SystemExit(1)

    print("\nQUALITY GATE: PASSED")

    try:
        client.get_registered_model(REGISTERED_MODEL_NAME)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise

        client.create_registered_model(
            name=REGISTERED_MODEL_NAME,
            description=(
                "Optimized SSD MobileNet V2 for "
                "resource-constrained edge devices."
            ),
        )

    run_id = run.info.run_id

    existing_versions = client.search_model_versions(
        f"name = '{REGISTERED_MODEL_NAME}'"
    )

    version = next(
        (
            item
            for item in existing_versions
            if item.run_id == run_id
        ),
        None,
    )

    if version is None:
        source = (
            f"{run.info.artifact_uri.rstrip('/')}/"
            "model/model.tflite"
        )

        version = client.create_model_version(
            name=REGISTERED_MODEL_NAME,
            source=source,
            run_id=run_id,
            description="Quality-gated INT8 model with Fast NMS",
        )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version.version,
        "format",
        "tflite",
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version.version,
        "precision",
        "int8",
    )

    client.set_model_version_tag(
        REGISTERED_MODEL_NAME,
        version.version,
        "nms",
        "fast",
    )

    client.set_registered_model_alias(
        REGISTERED_MODEL_NAME,
        "champion",
        version.version,
    )

    print("\nModel registered and promoted successfully")
    print(f"Name: {REGISTERED_MODEL_NAME}")
    print(f"Version: {version.version}")
    print("Alias: champion")
    print(f"Run ID: {run_id}")


if __name__ == "__main__":
    register_model()

