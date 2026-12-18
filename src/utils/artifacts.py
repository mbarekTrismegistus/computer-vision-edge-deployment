import hashlib
import json
from pathlib import Path


CANDIDATE_DIR = Path("models/candidate")


def save_candidate(model, metadata):
    CANDIDATE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = CANDIDATE_DIR / "model.tflite"
    metadata_path = CANDIDATE_DIR / "metadata.json"

    model_path.write_bytes(model)

    metadata = {
        **metadata,
        "format": "tflite",
        "sha256": hashlib.sha256(model).hexdigest(),
        "size_bytes": len(model),
        "size_mb": len(model) / 1024**2,
    }

    with metadata_path.open("w") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            allow_nan=False,
        )

    print(f"Candidate saved to: {model_path}")
    print(f"Metadata saved to: {metadata_path}")
    print(f"Model size: {metadata['size_mb']:.2f} MiB")

    return model_path
