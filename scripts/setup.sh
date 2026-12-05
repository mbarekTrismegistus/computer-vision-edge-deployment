#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== Setting up training environment ==="

uv sync --locked

echo "=== Setting up TensorFlow Object Detection API ==="

EXPORTER_COMMIT=$(uv run --no-sync python -c 'import yaml; print(yaml.safe_load(open("params.yaml"))["exporter"]["commit"])')

EXPORTER_DIR="${TF_MODELS_PATH:-$HOME/ssd-export/models}"

if [ ! -d "$EXPORTER_DIR/.git" ]; then
    mkdir -p "$(dirname "$EXPORTER_DIR")"
    git init "$EXPORTER_DIR"
    git -C "$EXPORTER_DIR" remote add origin https://github.com/tensorflow/models.git
    git -C "$EXPORTER_DIR" sparse-checkout init --cone
    git -C "$EXPORTER_DIR" sparse-checkout set research/object_detection
    git -C "$EXPORTER_DIR" fetch --depth 1 origin "$EXPORTER_COMMIT"
    git -C "$EXPORTER_DIR" checkout --detach FETCH_HEAD
fi

ACTUAL_COMMIT=$(git -C "$EXPORTER_DIR" rev-parse HEAD)

if [ "$ACTUAL_COMMIT" != "$EXPORTER_COMMIT" ]; then
    echo "Exporter commit mismatch"
    echo "Expected: $EXPORTER_COMMIT"
    echo "Actual: $ACTUAL_COMMIT"
    exit 1
fi

PYTHON_BIN="$(pwd)/.venv/bin/python"

echo "=== Compiling protobuf definitions ==="

(
    cd "$EXPORTER_DIR/research"
    "$PYTHON_BIN" -m grpc_tools.protoc -I=. --python_out=. object_detection/protos/*.proto
)

echo "=== Setting up evaluation environment ==="

if [ ! -d ".venv-edge" ]; then
    uv venv .venv-edge --python 3.11
fi

uv pip install --python .venv-edge/bin/python -r requirements-evaluation.txt

echo "=== Verifying SSD exporter ==="

PYTHONFAULTHANDLER=1 TF_USE_LEGACY_KERAS=1 PYTHONPATH="$EXPORTER_DIR/research" "$PYTHON_BIN" -c 'import object_detection.export_tflite_graph_tf2; print("SSD exporter import successful.")'

echo "=== Environment setup complete ==="
