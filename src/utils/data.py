import json
import random
from pathlib import Path


DATA_PATH = Path("data/raw/val2017")

ANNOTATIONS_PATH = Path(
    "data/raw/annotations/instances_val2017.json"
)

SPLIT_SEED = 42
EVALUATION_POOL_SIZE = 300


def load_images():
    with ANNOTATIONS_PATH.open() as file:
        annotations = json.load(file)

    return {
        image["id"]: image["file_name"]
        for image in annotations["images"]
    }


def get_data_split():
    image_ids = sorted(load_images())

    random.Random(SPLIT_SEED).shuffle(image_ids)

    evaluation_ids = image_ids[
        100:100 + EVALUATION_POOL_SIZE
    ]

    evaluation_set = set(evaluation_ids)

    calibration_ids = [
        image_id
        for image_id in image_ids
        if image_id not in evaluation_set
    ]

    return calibration_ids, evaluation_ids


def select_calibration_images(size, seed=42):
    calibration_ids, _ = get_data_split()

    if not 1 <= size <= len(calibration_ids):
        raise ValueError(
            f"Calibration size must be between "
            f"1 and {len(calibration_ids)}"
        )

    if seed != SPLIT_SEED:
        random.Random(seed).shuffle(calibration_ids)

    return calibration_ids[:size]


def select_evaluation_images(size=300, seed=42):
    _, evaluation_ids = get_data_split()

    if not 1 <= size <= len(evaluation_ids):
        raise ValueError(
            f"Evaluation size must be between "
            f"1 and {len(evaluation_ids)}"
        )

    if seed != SPLIT_SEED:
        random.Random(seed).shuffle(evaluation_ids)

    return evaluation_ids[:size]


def get_image_path(image_id):
    images = load_images()

    return DATA_PATH / images[image_id]
