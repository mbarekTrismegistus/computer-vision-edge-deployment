[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# Computer Vision Edge Deployment

An MLOps project for deploying resource-efficient object detection on constrained edge devices. The project optimizes a pretrained SSD MobileNet V2 detector, tracks experiments, versions artifacts, packages inference into lightweight containers, and centrally monitors a simulated fleet of five Raspberry Pi devices.

## Results at a glance

| Metric | Original SavedModel | Selected INT8 Fast NMS | Improvement |
|---|---:|---:|---:|
| mAP@[.50:.95] | 23.05% | 22.70% | 98.46% accuracy retained |
| Model size | 32.19 MiB | 6.41 MiB | 80.1% smaller |
| Mean inference latency | 79.38 ms | 41.44 ms | 47.8% lower |
| P95 inference latency | 124.66 ms | 45.50 ms | 63.5% lower |
| Inference throughput | 12.60 FPS | 24.13 FPS | 1.92× |
| Process RSS | 1290.17 MiB | 700.02 MiB | 45.7% lower |

These measurements were obtained in the TensorFlow evaluation environment on 300 COCO validation images, not on physical Raspberry Pi hardware. Standalone runtime and container results are reported separately below.

## Architecture

```mermaid
flowchart LR
    A[COCO 2017 and pretrained SSD] --> B[Conversion and quantization]
    B --> C[COCO evaluation]
    C --> D[MLflow tracking and registry]
    A --> E[DVC SSH storage]
    B --> E
    E --> F[Docker build]
    F --> G[Edge inference fleet]
    G --> H[Central Prometheus]
    H --> I[Grafana]
```

The development environment contains TensorFlow, evaluation tools, MLflow and DVC. Edge containers contain only the standalone TFLite runtime, image processing, FastAPI and lightweight metrics instrumentation. Prometheus and Grafana run centrally rather than on each device.

## Technology stack

| Technology | Responsibility |
|---|---|
| Python 3.11 / uv | Development environment and dependency management |
| TensorFlow 2.16.1 | Model conversion and quantization |
| TFLite Runtime 2.14.0 | Standalone edge inference |
| OpenCV / NumPy | Image preprocessing and postprocessing |
| pycocotools | COCO detection evaluation |
| MLflow 2.22.0 | Experiment tracking and model registry |
| DVC / SSH | Dataset and model artifact versioning |
| FastAPI / Uvicorn | HTTP inference service |
| Docker / Compose | Deployment and resource constraints |
| Prometheus 3.5.0 / Grafana 12.0.2 | Central monitoring and visualization |

## Repository structure

```text
.
├── src/                       # Conversion, evaluation and MLflow integration
├── edge/                      # Inference API, runtime and benchmark scripts
├── models/                    # DVC-tracked pretrained and optimized models
├── data/raw/                  # DVC-tracked COCO images and annotations
├── benchmarks/
│   ├── runtime/               # Thread-count experiments
│   ├── api/                   # HTTP benchmark
│   ├── docker/                # Resource profiles and sampled statistics
│   └── monitoring/            # Monitoring overhead experiments
├── monitoring/
│   ├── prometheus/            # Scrape configuration, targets and alerts
│   └── grafana/               # Dashboard generators and provisioning
├── Dockerfile
├── compose.yml
├── pyproject.toml
└── uv.lock
```

## Getting started

### Prerequisites

Git, uv, Python 3.11, Docker with Compose v2, and authorized SSH access to the configured DVC remote. Commands below assume a Linux host and execution from the repository root. Docker commands use `sudo`; omit it if your account already has appropriate access.

Clone this repository using its GitHub clone URL, then enter the repository directory.

```bash
uv sync --locked --python 3.11
```

Restore datasets and models:

```bash
uv run dvc pull
```

The configured remote is named `storage`. If a non-default SSH key is needed, configure its path locally (replace the example path with your authorized key):

```bash
uv run dvc remote modify --local storage keyfile ~/.ssh/YOUR_KEY
```

```bash
uv run dvc pull
```

Do not commit private keys or credentials. Remote access must be provisioned by the repository maintainers. A fresh-clone restoration on an independent machine has not yet been verified.

Start the complete fleet:

```bash
sudo docker compose up -d --build
```

```bash
sudo docker compose ps
```

| Service | Local URL |
|---|---|
| Edge API (pi-01) | http://localhost:8001/docs |
| Edge API (pi-02) | http://localhost:8002/docs |
| Edge API (pi-03) | http://localhost:8003/docs |
| Edge API (pi-04) | http://localhost:8004/docs |
| Edge API (pi-05) | http://localhost:8005/docs |
| Prometheus | http://localhost:9090/targets |
| Grafana fleet dashboard | http://localhost:3000/d/fleet-monitoring |

Grafana may require initial login and password setup. Stop the deployment with `sudo docker compose down`; named monitoring volumes are preserved unless explicitly removed.

## Dataset and evaluation methodology

The project uses the pretrained TensorFlow SSD MobileNet V2 320x320 COCO17 TPU-8 model and COCO 2017 validation images with instance annotations. No training from scratch is performed. Post-training quantization uses representative calibration images. Evaluation uses 300 images selected deterministically with seed 42, excluding the reserved calibration images (including the extended 500-image calibration set). Five warmup runs precede timed evaluation. COCO bounding-box AP, inference latency, throughput, process RSS and artifact size are measured.

The official SSD export has a fixed 300×300 input despite the original model name. Its preprocessing converts BGR to RGB, resizes, normalizes to [-1, 1] and applies the interpreter's quantization parameters when necessary. The direct conversion and official export use different preprocessing/export paths; comparisons therefore reflect complete model variants rather than isolated precision changes.

## Model optimization

| Variant | mAP50:95 (%) | mAP50 (%) | mAP75 (%) | Mean ms | P95 ms | FPS | Size MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| SavedModel FP32 | 23.05 | 36.74 | 22.98 | 79.38 | 124.66 | 12.60 | 32.19 |
| TFLite FP32 | 23.39 | 37.08 | 24.18 | 82.36 | 110.99 | 12.14 | 23.72 |
| TFLite FP16 | 23.38 | 37.13 | 24.19 | 75.55 | 80.24 | 13.24 | 12.17 |
| Direct INT8 | 13.69 | 21.63 | 13.92 | 117.08 | 121.35 | 8.54 | 7.21 |
| Dynamic quantization | 8.57 | 13.63 | 8.57 | 108.40 | 116.22 | 9.22 | 6.71 |
| Fixed-shape INT8 | 13.69 | 21.63 | 13.92 | 119.16 | 135.95 | 8.39 | 7.21 |
| INT8, 500 calibration images | 13.42 | 21.66 | 14.13 | 117.86 | 123.00 | 8.48 | 7.21 |
| Official FP32 | 23.73 | 37.15 | 23.68 | 145.41 | 154.28 | 6.88 | 23.14 |
| Official INT8, regular NMS | 23.36 | 36.73 | 23.99 | 143.25 | 151.14 | 6.98 | 6.41 |
| **Official INT8, Fast NMS** | **22.70** | **35.26** | **23.61** | **41.44** | **45.50** | **24.13** | **6.41** |

Direct INT8 conversion substantially degraded accuracy and did not improve CPU latency. Increasing calibration size and fixing the input shape did not resolve this. The TensorFlow Object Detection API's SSD-specific TFLite export restored comparable accuracy using its detection postprocessing operator. Switching from regular to fast NMS then reduced mean latency by approximately 71.1% relative to official INT8 with regular NMS.

The selected model is `models/optimized/ssd_mobilenet_v2_official_int8_fast.tflite`. It uses INT8 input and floating-point detection outputs; it is not claimed to be an entirely integer-only execution graph. FP16 remains a useful alternative when accuracy preservation is prioritized.

### Re-run evaluation

```bash
uv run python -m src.evaluate --model official_int8_fast --samples 300 --seed 42 --no-mlflow
```

Replace the model argument with `savedmodel`, `fp32`, `fp16`, `int8`, `int8_dynamic`, `int8_fixed`, `int8_calib500`, `official_fp32` or `official_int8` to evaluate other restored variants. Outputs are written under `outputs/`.

The official SSD export additionally requires the TensorFlow Object Detection API and its export dependencies. The intermediate export graphs are not tracked; fully pinned regeneration of these graphs is still pending. DVC restoration allows evaluation and deployment without repeating export.

### Detection example

![Object detection example](docs/screenshots/object-detection.jpg)

## Experiment tracking and artifact management

Start MLflow in a separate terminal:

```bash
uv run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
```

Open http://localhost:5000. The experiment `SSD MobileNet V2 Edge Optimization` records parameters, metrics, predictions, evaluation image IDs and model artifacts.

```bash
uv run python -m src.evaluate --model official_int8_fast --samples 300 --seed 42
```

```bash
uv run python -m src.register_model
```

The selected artifact is registered as `ssd-mobilenet-v2-edge` with alias `champion`. The registry stores a raw TFLite artifact, not an MLflow pyfunc model. The local MLflow database is not committed; historical runs can be imported with `src.import_experiments` when their original evaluation outputs are available.

![MLflow experiment comparison](docs/screenshots/mlflow-experiments.png)

![MLflow model registry](docs/screenshots/mlflow-registry.png)

DVC tracks the COCO validation images, annotations, original model and optimized model directory. Git stores the corresponding `.dvc` metadata and source code, while the SSH remote stores the actual artifacts. Authorized maintainers can synchronize changes using `uv run dvc push`; consumers use `uv run dvc pull`.

## Edge inference API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service and model readiness |
| GET | `/model` | Model name, size, input shape, dtype and threads |
| POST | `/predict?threshold=0.5` | Multipart image inference |
| GET | `/metrics` | Prometheus exposition |
| GET | `/docs` | Interactive API documentation |

```bash
curl -sS http://localhost:8001/health
```

```bash
curl -sS http://localhost:8001/model
```

```bash
curl -sS -X POST 'http://localhost:8001/predict?threshold=0.5' -F 'file=@data/raw/val2017/000000000139.jpg;type=image/jpeg' | python -m json.tool
```

Predictions include model name, inference and processing durations, image dimensions, detection count, COCO labels, confidence scores and pixel bounding boxes. The API validates supported image types, input size and confidence threshold. The container runs as a non-root user with a health check and one Uvicorn worker. Host ports bind to loopback; production authentication, network security and stronger upload resource controls remain outside the current implementation.

## Standalone runtime benchmark

The standalone runtime was evaluated on a fixed COCO image, with five warmups and 100 timed inferences per thread configuration.

| Threads | Mean ms | P95 ms | FPS | Process RSS MiB | CPU % |
|---:|---:|---:|---:|---:|---:|
| 1 | 180.37 | 188.90 | 5.54 | 76.82 | 99.30 |
| 2 | 146.84 | 173.74 | 6.81 | 77.70 | 211.18 |
| 4 | 203.30 | 292.35 | 4.92 | 77.71 | 272.75 |
| 8 | 282.79 | 328.72 | 3.54 | 77.98 | 342.48 |

Two threads offered the best throughput on the tested host. One thread is used for the most constrained profiles. These measurements are not directly comparable with the TensorFlow evaluation benchmark because the runtime, workload and threading differ.

Create a separate lightweight environment:

```bash
uv venv .venv-edge --python 3.11
```

```bash
uv pip install --python .venv-edge/bin/python -r edge/requirements.txt
```

```bash
for threads in 1 2 4 8; do .venv-edge/bin/python -m edge.test_runtime --threads "$threads"; done
```

Raw results: [`benchmarks/runtime/`](benchmarks/runtime/).

## HTTP API benchmark

The standalone API processed 100/100 sequential requests successfully using two inference threads.

| Metric | Result |
|---|---:|
| Mean HTTP latency | 153.65 ms |
| P95 HTTP latency | 184.52 ms |
| P99 HTTP latency | 199.22 ms |
| Mean inference latency | 144.72 ms |
| Mean processing latency | 147.06 ms |
| HTTP overhead beyond processing | 6.58 ms |
| Throughput | 6.50 requests/s |
| Sampled process RSS | 106.67 MiB |

Raw results: [`benchmarks/api/benchmark.json`](benchmarks/api/benchmark.json).

## Docker resource-constrained deployment

The image uses Python 3.11 slim Bookworm and excludes the full TensorFlow development stack and dataset. The original image build reported approximately 542 MB disk usage and 138 MB content size (Docker storage accounting, not model size).

Each profile was tested independently with 100 sequential requests. All completed successfully with no observed OOM termination.

| Profile | CPU quota | RAM MiB | Threads | Mean HTTP ms | P95 ms | Req/s | Mean memory MiB | Max sampled MiB | Mean CPU % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unrestricted | — | — | 2 | 150.20 | 171.27 | 6.66 | 59.15 | 66.88 | 195.34 |
| Highly constrained | 1 | 128 | 1 | 203.63 | 248.81 | 4.91 | 58.12 | 62.58 | 93.39 |
| Low resource | 1 | 256 | 1 | 195.29 | 198.06 | 5.12 | 59.18 | 65.68 | 93.50 |
| Standard edge | 2 | 256 | 2 | 156.24 | 179.43 | 6.40 | 59.40 | 63.93 | 185.95 |
| High performance | 4 | 512 | 2 | 153.10 | 184.10 | 6.53 | 57.09 | 60.12 | 195.22 |

The standard profile retains approximately 96.1% of unrestricted throughput. Even the 128 MiB profile successfully handled the tested workload. Memory values are sampled Docker statistics, not guaranteed peak memory; CPU percentages use the convention that 100% corresponds to one core. These are historical single-container experiments, not simultaneous fleet benchmarks.

Raw results and sampled statistics: [`benchmarks/docker/`](benchmarks/docker/).

## Centralized monitoring

Each inference service exposes counters, gauges and histograms through `/metrics`. Prometheus scrapes every five seconds, stores historical time series in a persistent volume and evaluates alert rules. Grafana queries Prometheus using provisioned dashboards. Prometheus retention is configured for 15 days and 1 GB.

Metrics cover request counts and status codes, inference and HTTP latency, successful predictions, detected objects, model size and readiness, process CPU and resident memory. P95 values in Grafana are histogram estimates. Resource utilization is normalized against configured device quotas; process RSS is not total container memory.

### Monitoring overhead

Three repetitions of 300 sequential requests per configuration were measured under the standard edge resource profile. Values are mean ± sample standard deviation across repetitions.

| Configuration | HTTP mean ms | P95 ms | Inference mean ms | Req/s | Observed overhead |
|---|---:|---:|---:|---:|---:|
| Baseline | 156.45 ± 2.12 | 185.09 ± 3.40 | 146.67 ± 1.95 | 6.39 ± 0.09 | 0% |
| Instrumented | 175.34 ± 20.30 | 248.68 ± 68.53 | 162.93 ± 18.61 | 5.75 ± 0.67 | 12.07% |
| Monitored | 158.25 ± 2.82 | 189.48 ± 11.73 | 147.44 ± 2.55 | 6.32 ± 0.11 | 1.15% |

The fully monitored configuration showed an observed mean latency increase of 1.15%. The instrumented-only configuration exhibited much higher variability, with approximately 86% of its additional latency occurring inside measured inference. Host variability is a plausible explanation, not a proven cause. The result is not a universal overhead guarantee.

Raw results: [`benchmarks/monitoring/`](benchmarks/monitoring/). The historical baseline requires the original uninstrumented image; rebuilding the current source alone does not reproduce it.

## Five-device Raspberry Pi simulation

```mermaid
flowchart LR
    W[COCO workload simulator] --> P1[pi-01]
    W --> P2[pi-02]
    W --> P3[pi-03]
    W --> P4[pi-04]
    W --> P5[pi-05]
    M[Central Prometheus] -->|Scrape metrics| P1 & P2 & P3 & P4 & P5
    G[Grafana] -->|PromQL| M
```

| Device | Host port | CPU quota | RAM MiB | Threads |
|---|---:|---:|---:|---:|
| pi-01 | 8001 | 1 | 128 | 1 |
| pi-02 | 8002 | 1 | 256 | 1 |
| pi-03 | 8003 | 2 | 256 | 2 |
| pi-04 | 8004 | 2 | 512 | 2 |
| pi-05 | 8005 | 4 | 512 | 2 |

All devices run the same image and optimized model in independent containers. Prometheus uses file-based discovery through `monitoring/prometheus/targets.json`, attaching device IDs and resource limits to each target. The fleet dashboard provides global availability and throughput, per-device filtering, latency, resource utilization, errors and firing alerts.

Run a concurrent workload after creating the lightweight environment described above:

```bash
.venv-edge/bin/python -m edge.simulate_fleet --duration 300 --fps 2
```

This requests two frames per second per device (ten across the fleet). Actual throughput depends on available host resources. Each worker sends randomly selected COCO images independently.

![Prometheus fleet targets](docs/screenshots/prometheus-targets.png)

![Fleet monitoring dashboard — part 1](docs/screenshots/grafana-fleet.png)

![Fleet monitoring dashboard — part 2](docs/screenshots/grafana-fleet2.png)

![Fleet monitoring dashboard — part 3](docs/screenshots/grafana-fleet3.png)

![Fleet monitoring dashboard — part 4](docs/screenshots/grafana-fleet4.png)

### Failure detection and recovery

While the workload runs, stop one device:

```bash
sudo docker compose stop pi-03
```

After approximately 25 seconds, inspect http://localhost:9090/alerts and the fleet dashboard. `EdgeServiceDown` should fire for pi-03 while the remaining devices continue inference. Restore the device:

```bash
sudo docker compose start pi-03
```

Other alert rules cover high inference latency, high process memory and CPU utilization, server errors and model unavailability. Alerts are evaluated centrally; external notification delivery is not implemented.

![Grafana device failure detection](docs/screenshots/grafana-device-offline.png)

![Prometheus firing alert](docs/screenshots/alert.png)

## Limitations and reproducibility

- Docker CPU and memory quotas simulate resource constraints, not Raspberry Pi ARM hardware. All containers compete for the same physical host resources.
- Evaluation uses a 300-image subset, not the full COCO validation set. Runtime and API benchmarks use a fixed image and sequential requests.
- TensorFlow and standalone TFLite measurements differ in runtime and threading; they should not be interpreted as directly equivalent.
- Docker memory samples can miss transient peaks; process RSS and container memory accounting are different metrics.
- DVC access requires authorization. Fresh-clone validation and fully pinned official export regeneration remain pending.
- The simulation uses local networking and does not implement a production VPN, device authentication or automatic device registration.

## Roadmap

- [x] Baseline evaluation and TFLite optimization
- [x] MLflow experiment tracking and model registry
- [x] DVC artifact versioning and SSH remote
- [x] Lightweight inference API and Docker deployment
- [x] Resource-constrained benchmarks
- [x] Centralized monitoring and five-device simulation
- [ ] Remote model distribution, version verification and rollback
- [ ] Automated tests and CI/CD
- [ ] End-to-end reproducibility validation

## License

This project was developed for academic and educational purposes.

The original source code is licensed under the [MIT License](LICENSE).

The COCO dataset, pretrained SSD MobileNet V2 model, and
third-party components remain subject to their respective licenses.

## References

- [COCO dataset](https://cocodataset.org/)
- [TensorFlow Object Detection API](https://github.com/tensorflow/models/tree/master/research/object_detection)
- [TensorFlow Lite post-training quantization](https://www.tensorflow.org/lite/performance/post_training_quantization)
- [MLflow](https://mlflow.org/)
- [DVC](https://dvc.org/)
- [Prometheus](https://prometheus.io/)
- [Grafana](https://grafana.com/)


