[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Computer Vision Edge Deployment

An end-to-end MLOps project for optimizing and deploying an object-detection model to a resource-constrained edge fleet. The project combines TensorFlow Lite optimization, reproducible evaluation, DVC artifact versioning, MLflow experiment tracking and model registration, GitHub Actions automation, containerized inference, and centralized monitoring.

The edge environment simulates five Raspberry Pi devices using Docker resource constraints. It is a simulation on a shared host, not a benchmark on physical Raspberry Pi hardware.

## Table of contents

- [Project overview](#project-overview)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Dataset and evaluation](#dataset-and-evaluation)
- [Model optimization](#model-optimization)
- [Experiment tracking and versioning](#experiment-tracking-and-versioning)
- [CI/CD pipeline](#cicd-pipeline)
- [Edge inference API](#edge-inference-api)
- [Edge fleet deployment](#edge-fleet-deployment)
- [Model deployment and recovery](#model-deployment-and-recovery)
- [Performance benchmarks](#performance-benchmarks)
- [Monitoring and observability](#monitoring-and-observability)
- [Failure detection](#failure-detection)
- [Limitations](#limitations)
- [License and references](#license-and-references)

## Project overview

The project uses the pretrained **SSD MobileNet V2 320×320 COCO17** object-detection model. Several conversion and quantization strategies were evaluated to find a model suitable for CPU-based edge inference.

The selected optimization is the TensorFlow Object Detection API's SSD-specific INT8 TFLite export with Fast NMS. This approach retained accuracy much better than the direct INT8 conversion experiments while substantially reducing model size and inference latency in the TensorFlow evaluation environment.

The complete workflow covers:

1. Dataset and pretrained-model management with DVC.
2. Model conversion, optimization and evaluation.
3. Experiment tracking and model registration with MLflow.
4. Automated training and evaluation through GitHub Actions.
5. Containerized inference on five simulated edge devices.
6. Centralized metrics, dashboards and alerting.
7. Model version deployment, health verification and rollback.

## Architecture

### Model development and CI/CD

```mermaid
flowchart TD
    A[Git repository] --> B[GitHub Actions]
    B --> C[DVC pull]
    C --> D[Training and optimization pipeline]
    D --> E[Candidate evaluation]
    E --> F[DVC push]
    F --> G[MLflow experiment tracking]
    G --> H{Quality gates}
    H -->|Pass| I[Model registration]
    I --> J[Champion alias]
    H -->|Fail| K[Pipeline failure]
```

The pipeline targets `master`. Pull requests from branches in the same repository run validation, DVC restoration, and model evaluation; they do not push DVC artifacts or modify MLflow. A push to `master` runs the same pipeline and, after successful evaluation, pushes DVC artifacts, logs the candidate to MLflow, applies the quality gate, and registers and promotes an approved model.

### Edge deployment and monitoring

```mermaid
flowchart TD
    A[MLflow champion on VPS] --> B[Model deployment updater]
    B --> C[Artifact verification]
    C --> D[Versioned local model repository]
    C --> E[Active model]
    E --> F[Five edge containers]
    F --> G[Prometheus]
    G --> H[Grafana]
    B --> I[Health checks and rollback]
```

The updater polls the MLflow Model Registry for the `champion` alias. When a new version is detected, it downloads the TFLite artifact, verifies its integrity, archives the version and manifest in the local model repository, and updates the active model. It then restarts the edge containers and checks their health. If deployment fails, the previous model is restored.

The five inference containers share the same optimized model and application image, but have different CPU, memory and thread limits. Prometheus collects metrics from each device, and Grafana provides centralized fleet visibility.

## Technology stack

| Technology | Responsibility |
|---|---|
| Python 3.11 and uv | Development environment and dependency management |
| TensorFlow 2.16.1 | Model conversion and optimization |
| TensorFlow Lite | Optimized model format |
| TFLite Runtime 2.14.0 | Lightweight edge inference |
| OpenCV and NumPy | Image preprocessing |
| pycocotools | COCO detection evaluation |
| DVC | Dataset and model artifact versioning |
| MLflow 2.22.0 | Experiment tracking and model registry |
| GitHub Actions | CI/CD automation |
| FastAPI and Uvicorn | Edge inference API |
| Docker and Compose | Containerization and resource constraints |
| Prometheus 3.5.0 | Metrics collection and alert evaluation |
| Grafana 12.0.2 | Monitoring dashboards |

## Repository structure

```text
.
├── .github/workflows/       # GitHub Actions pipeline
├── benchmarks/              # Runtime, API, Docker and monitoring results
├── data/raw/                # DVC-managed COCO validation data
├── deployment/
│   ├── active/                # Model currently mounted by the edge containers
│   └── model_repository/      # Versioned model artifacts and manifest
├── docs/screenshots/        # Project screenshots
├── edge/                     # Inference API and edge benchmarks
├── models/                   # DVC-managed pretrained and optimized models
├── monitoring/
│   ├── prometheus/           # Scrape configuration and alert rules
│   └── grafana/              # Dashboards and provisioning
├── scripts/                  # Environment setup scripts
├── src/                      # Model pipeline and MLflow integration
├── Dockerfile                # Edge inference image
├── Dockerfile.updater        # Model deployment updater image
├── compose.yml               # Edge fleet and monitoring services
├── dvc.yaml                  # Reproducible pipeline definition
├── dvc.lock                  # Resolved DVC pipeline dependencies
├── params.yaml               # Experiment and quality-gate parameters
├── pyproject.toml            # Python project configuration
└── uv.lock                   # Locked Python dependencies
```

## Getting started

### Prerequisites

- Git
- Python 3.11
- uv
- Docker Engine and Docker Compose v2
- SSH access to the configured DVC remote
- Private network or SSH-tunnel access to the MLflow tracking server

Commands assume Linux and execution from the repository root. Docker commands use `sudo`.

### Install dependencies

```bash
uv sync --locked --python 3.11
```

### Restore DVC-managed artifacts

```bash
uv run --no-sync dvc pull
```

The configured DVC remote is named `storage` and uses SSH. DVC uses the SSH authentication available in the current environment. The remote URL and project configuration are stored in `.dvc/config`; private authentication material is kept outside the repository.

### Start the edge fleet and monitoring stack

The model updater connects to MLflow at `http://127.0.0.1:5000`. Make the VPS MLflow service reachable through the configured private connection or SSH tunnel before starting the updater.

```bash
sudo docker compose up -d --build
```

Inspect service status:

```bash
sudo docker compose ps
```

| Service | Local address |
|---|---|
| pi-01 API | http://localhost:8001/docs |
| pi-02 API | http://localhost:8002/docs |
| pi-03 API | http://localhost:8003/docs |
| pi-04 API | http://localhost:8004/docs |
| pi-05 API | http://localhost:8005/docs |
| Prometheus | http://localhost:9090/targets |
| Grafana | http://localhost:3000 |

Stop the stack:

```bash
sudo docker compose down
```

Named monitoring volumes are preserved unless explicitly removed.

## Dataset and evaluation

The project uses the COCO 2017 validation dataset and a pretrained TensorFlow SSD MobileNet V2 model. It does not train the detector from scratch. The optimization workflow applies post-training quantization using representative calibration images.

The configured evaluation uses:

- 300 validation images.
- Random seed 42.
- Five warmup runs.
- Two inference threads.
- COCO bounding-box average precision.
- Mean and P95 inference latency.
- Throughput, process RSS and model artifact size.

Calibration images are kept separate from evaluation images to avoid evaluating on the calibration subset.

The official SSD export uses a fixed 300×300 input. Its preprocessing converts BGR images to RGB, resizes and normalizes the input, and handles interpreter quantization parameters.

### Re-run evaluation

```bash
uv run python -m src.evaluate --model official_int8_fast --samples 300 --seed 42 --no-mlflow
```

Other available model variants include `savedmodel`, `fp32`, `fp16`, `int8`, `int8_dynamic`, `int8_fixed`, `int8_calib500`, `official_fp32` and `official_int8`.

Evaluation outputs are written under `outputs/`.

The official SSD export requires the TensorFlow Object Detection API and its export dependencies. Intermediate export graphs are not tracked, so regeneration requires the corresponding exporter setup. DVC restoration avoids repeating the export when the required artifacts are already available.

## Model optimization

The project evaluated several model representations and quantization approaches.

| Variant | mAP50:95 (%) | mAP50 (%) | Mean latency (ms) | Size (MiB) |
|---|---:|---:|---:|---:|
| SavedModel FP32 | 23.05 | 36.74 | 79.38 | 32.19 |
| TFLite FP32 | 23.39 | 37.08 | 82.36 | 23.72 |
| TFLite FP16 | 23.38 | 37.13 | 75.55 | 12.17 |
| Direct INT8 | 13.69 | 21.63 | 117.08 | 7.21 |
| Dynamic quantization | 8.57 | 13.63 | 108.40 | 6.71 |
| Fixed-shape INT8 | 13.69 | 21.63 | 119.16 | 7.21 |
| INT8, 500 calibration images | 13.42 | 21.66 | 117.86 | 7.21 |
| Official FP32 | 23.73 | 37.15 | 145.41 | 23.14 |
| Official INT8, regular NMS | 23.36 | 36.73 | 143.25 | 6.41 |
| **Official INT8, Fast NMS** | **22.70** | **35.26** | **41.44** | **6.41** |

The selected model is:

```text
models/optimized/ssd_mobilenet_v2_official_int8_fast.tflite
```

Compared with the original SavedModel, the selected model is approximately 80.1% smaller and retains approximately 98.46% of its mAP@[.50:.95] accuracy.

Direct INT8 conversion substantially reduced accuracy and did not improve CPU latency. The SSD-specific export restored comparable accuracy through its detection postprocessing operator. Fast NMS then significantly reduced latency relative to the regular-NMS export.

The selected model uses INT8 input and floating-point detection outputs. It is not claimed to be an entirely integer-only execution graph.

**Benchmark interpretation:** the table above reports the TensorFlow evaluation environment. The separate MLflow CI candidate run reported mAP50-95 of approximately 0.2280, mean latency of approximately 54.98 ms and model size of approximately 6.41 MB. These measurements were obtained under a different runtime and execution environment and should not be directly compared as if they were one benchmark.

## Experiment tracking and versioning

### MLflow

MLflow records experiment parameters, evaluation metrics, predictions, evaluation image IDs and model artifacts.

The main experiment is:

```text
SSD MobileNet V2 Edge Optimization
```

The registered model is:

```text
ssd-mobilenet-v2-edge
```

The `champion` alias identifies the approved model version for deployment.

The registered artifact is a TFLite model, not an MLflow pyfunc model.

The MLflow server is hosted on the VPS and is accessed through authorized private connectivity. The local MLflow database is not committed to Git.

### DVC

DVC tracks the dataset and model artifacts. Git stores the `.dvc` metadata and pipeline definitions, while the configured SSH remote stores the actual large artifacts.

Restore artifacts:

```bash
uv run --no-sync dvc pull
```

Upload generated artifacts:

```bash
uv run --no-sync dvc push
```

Reproduce the pipeline:

```bash
uv run --no-sync dvc repro
```

## CI/CD pipeline

The GitHub Actions workflow is defined in:

```text
.github/workflows/ml-pipeline.yml
```

It runs on pull requests targeting `master` and pushes to `master`. Pull-request runs from the same repository execute the model pipeline without publishing artifacts or changing the MLflow registry.

### Validation job

The validation job checks Python syntax and patch formatting.

### Model pipeline job

On a push to `master`, the pipeline:

1. Checks out the repository.
2. Sets up uv and the Python environment.
3. Configures SSH authentication for the VPS.
4. Pulls DVC dependencies.
5. Reproduces the DVC training and evaluation stages.
6. Pushes generated DVC artifacts.
7. Opens a private SSH tunnel to the MLflow server.
8. Tracks the candidate experiment.
9. Applies model quality gates.
10. Registers and promotes an approved model in MLflow.

### Quality gates

The configured thresholds in `params.yaml` include:

| Condition | Threshold |
|---|---:|
| Minimum mAP50:95 | 0.22 |
| Minimum accuracy retention | 95% |
| Minimum latency improvement | 5% |
| Maximum model size | 10 MB |

A candidate that fails the quality gate must not be promoted as the champion.

GitHub Actions authenticates to the VPS using repository-level SSH secrets. Authentication material is supplied to the workflow at runtime and is not stored in the repository.

## Edge inference API

Each edge container exposes a FastAPI service.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service and model readiness |
| GET | `/model` | Model metadata and runtime configuration |
| POST | `/predict?threshold=0.5` | Image inference |
| GET | `/metrics` | Prometheus metrics |
| GET | `/docs` | Interactive API documentation |

Example health check:

```bash
curl -sS http://localhost:8001/health
```

Inspect the loaded model:

```bash
curl -sS http://localhost:8001/model
```

Submit an image:

```bash
curl -sS -X POST 'http://localhost:8001/predict?threshold=0.5' -F 'file=@data/raw/val2017/000000000139.jpg;type=image/jpeg' | python -m json.tool
```

Predictions include detection labels, confidence scores, bounding boxes, image dimensions and timing information.

The inference container uses a lightweight TFLite runtime instead of the full TensorFlow development environment. It runs as a non-root user.

## Edge fleet deployment

The project simulates five Raspberry Pi devices using independent Docker containers.

| Device | Host port | CPU quota | RAM limit | Threads |
|---|---:|---:|---:|---:|
| pi-01 | 8001 | 1 | 128 MiB | 1 |
| pi-02 | 8002 | 1 | 256 MiB | 1 |
| pi-03 | 8003 | 2 | 256 MiB | 2 |
| pi-04 | 8004 | 2 | 512 MiB | 2 |
| pi-05 | 8005 | 4 | 512 MiB | 2 |

All five devices use the same inference image and model, while their CPU, memory and thread settings differ.

Run the simulated workload:

```bash
.venv-edge/bin/python -m edge.simulate_fleet --duration 300 --fps 2
```

This requests two frames per second per device. Actual throughput depends on the available host resources.

### Runtime environment

Create the lightweight environment:

```bash
uv venv .venv-edge --python 3.11
```

Install edge dependencies:

```bash
uv pip install --python .venv-edge/bin/python -r edge/requirements.txt
```

Run the thread benchmark:

```bash
for threads in 1 2 4 8; do .venv-edge/bin/python -m edge.test_runtime --threads "$threads"; done
```

## Model deployment and recovery

The model deployment component is responsible for detecting a newly approved champion, retrieving its TFLite artifact, validating its integrity, updating the active model and restarting the edge devices.

The updater polls the MLflow `champion` alias at the configured interval (60 seconds in the Compose service). When the champion changes, it:

1. Downloads the registered TFLite artifact from MLflow.
2. Verifies the downloaded artifact using its expected size and SHA-256 checksum.
3. Stores the versioned artifact and updates `manifest.json` in `deployment/model_repository/`.
4. Saves the current active model as the rollback copy.
5. Replaces `deployment/active/model.tflite`.
6. Restarts the five edge containers and checks each device's `/health` endpoint.
7. Restores the previous model and restarts the fleet if the health check fails.

The `model-registry` Compose service serves the local versioned repository over HTTP on `127.0.0.1:8081`. The updater writes the downloaded champion into this repository and updates the active model from the verified artifact. The MLflow registry remains the source of truth for the approved `champion` version.

## Performance benchmarks

### Standalone runtime

The standalone runtime benchmark uses a fixed COCO image, five warmup runs and 100 timed inferences per thread configuration.

| Threads | Mean (ms) | P95 (ms) | FPS | Process RSS (MiB) |
|---:|---:|---:|---:|---:|
| 1 | 180.37 | 188.90 | 5.54 | 76.82 |
| 2 | 146.84 | 173.74 | 6.81 | 77.70 |
| 4 | 203.30 | 292.35 | 4.92 | 77.71 |
| 8 | 282.79 | 328.72 | 3.54 | 77.98 |

Two threads provided the best throughput on the tested host. One thread is used for the most constrained device profiles.

### HTTP API

The standalone API benchmark completed 100 of 100 sequential requests successfully.

| Metric | Result |
|---|---:|
| Mean HTTP latency | 153.65 ms |
| P95 HTTP latency | 184.52 ms |
| P99 HTTP latency | 199.22 ms |
| Mean inference latency | 144.72 ms |
| Throughput | 6.50 requests/s |
| Sampled process RSS | 106.67 MiB |

### Docker resource constraints

Each profile was tested independently with 100 sequential requests.

| Profile | CPU quota | RAM | Threads | Mean HTTP latency | P95 latency | Requests/s |
|---|---:|---:|---:|---:|---:|---:|
| Unrestricted | — | — | 2 | 150.20 ms | 171.27 ms | 6.66 |
| Highly constrained | 1 | 128 MiB | 1 | 203.63 ms | 248.81 ms | 4.91 |
| Low resource | 1 | 256 MiB | 1 | 195.29 ms | 198.06 ms | 5.12 |
| Standard edge | 2 | 256 MiB | 2 | 156.24 ms | 179.43 ms | 6.40 |
| High performance | 4 | 512 MiB | 2 | 153.10 ms | 184.10 ms | 6.53 |

All tested profiles completed the workload without observed OOM termination. These are isolated container experiments, not simultaneous five-device fleet benchmarks.

Raw results are stored under `benchmarks/`.

## Monitoring and observability

Each edge service exposes Prometheus metrics through `/metrics`.

Prometheus scrapes the five devices every five seconds and evaluates alert rules. Grafana uses Prometheus as its data source and provides provisioned dashboards.

The monitoring system covers:

- Request counts and HTTP status codes.
- Inference and HTTP latency.
- Successful predictions and detected objects.
- Model readiness and model size.
- Process CPU and resident memory.
- Device availability and fleet-level performance.

Prometheus retention is configured for 15 days and 1 GB.

### Monitoring overhead

The monitoring experiment compared baseline, instrumented and fully monitored configurations.

| Configuration | Mean HTTP latency | P95 latency | Throughput |
|---|---:|---:|---:|
| Baseline | 156.45 ± 2.12 ms | 185.09 ± 3.40 ms | 6.39 ± 0.09 req/s |
| Instrumented | 175.34 ± 20.30 ms | 248.68 ± 68.53 ms | 5.75 ± 0.67 req/s |
| Monitored | 158.25 ± 2.82 ms | 189.48 ± 11.73 ms | 6.32 ± 0.11 req/s |

The fully monitored configuration showed an observed mean latency increase of approximately 1.15%. This is an experimental result, not a universal monitoring-overhead guarantee.

## Failure detection

The project includes Prometheus alert rules for device unavailability, high inference latency, CPU and memory utilization, server errors and model availability.

To simulate a device failure:

```bash
sudo docker compose stop pi-03
```

Inspect the alerts:

```text
http://localhost:9090/alerts
```

Restore the device:

```bash
sudo docker compose start pi-03
```

The remaining devices continue operating independently while the unavailable device is detected.

External alert notification delivery is not implemented.

## Limitations

- The five-device deployment is a Docker simulation, not a deployment on physical Raspberry Pi boards.
- All simulated devices share the same physical host.
- Model evaluation uses a 300-image COCO validation subset, not the complete validation dataset.
- TensorFlow evaluation and standalone TFLite runtime measurements use different execution environments and are not directly interchangeable.
- Docker resource samples may miss transient memory peaks.
- DVC restoration requires authorized remote access.
- Regeneration of the official SSD export requires its external TensorFlow Object Detection API dependencies.
- Production device authentication, secure fleet networking, remote device registration and external alert delivery are outside the current implementation.

## License

This project was developed for academic and educational purposes.

The original source code is licensed under the [MIT License](LICENSE). The COCO dataset, pretrained SSD MobileNet V2 model and third-party dependencies remain subject to their respective licenses.

## References

- [COCO dataset](https://cocodataset.org/)
- [TensorFlow Object Detection API](https://github.com/tensorflow/models/tree/master/research/object_detection)
- [TensorFlow Lite post-training quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [MLflow](https://mlflow.org/)
- [DVC](https://dvc.org/)
- [Prometheus](https://prometheus.io/)
- [Grafana](https://grafana.com/)


## License

This project was developed for academic and educational purposes.

The original source code is licensed under the [MIT License](LICENSE).

The COCO dataset, pretrained SSD MobileNet V2 model, and
third-party components remain subject to their respective licenses.
