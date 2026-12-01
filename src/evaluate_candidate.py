import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tflite_runtime.interpreter import Interpreter
from tqdm import tqdm

from src.utils.config import load_config
from src.utils.data import (
    DATA_PATH,
    ANNOTATIONS_PATH,
    select_evaluation_images,
)


def load_model(model_path, threads):
    interpreter = Interpreter(
        model_path=str(model_path),
        num_threads=threads,
    )

    interpreter.allocate_tensors()

    signatures = interpreter.get_signature_list()

    if "serving_default" not in signatures:
        raise ValueError("Missing serving_default signature")

    signature = signatures["serving_default"]

    if signature["inputs"] != ["input"]:
        raise ValueError("Incompatible model input")

    expected_outputs = {
        "output_0",
        "output_1",
        "output_2",
        "output_3",
    }

    if set(signature["outputs"]) != expected_outputs:
        raise ValueError("Incompatible model outputs")

    input_details = interpreter.get_input_details()[0]

    if list(input_details["shape"]) != [1, 300, 300, 3]:
        raise ValueError("Incompatible input shape")

    if input_details["dtype"] not in (
        np.float32,
        np.int8,
        np.uint8,
    ):
        raise ValueError("Incompatible input dtype")

    return interpreter, input_details


def preprocess(image, input_details):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (300, 300))

    tensor = image.astype(np.float32)
    tensor = tensor * (2.0 / 255.0) - 1.0

    dtype = input_details["dtype"]

    if np.issubdtype(dtype, np.integer):
        scale, zero_point = input_details["quantization"]

        if scale <= 0:
            raise ValueError("Invalid quantization scale")

        limits = np.iinfo(dtype)

        tensor = np.clip(
            np.round(tensor / scale + zero_point),
            limits.min,
            limits.max,
        )

    return np.expand_dims(
        tensor.astype(dtype),
        axis=0,
    )


def detect(runner, input_details, image):
    tensor = preprocess(image, input_details)

    start = time.perf_counter()

    outputs = runner(input=tensor)

    latency = (time.perf_counter() - start) * 1000

    for value in outputs.values():
        if not np.all(np.isfinite(value)):
            raise ValueError("Non-finite model output")

    boxes = outputs["output_3"][0]
    scores = outputs["output_1"][0]
    classes = outputs["output_2"][0] + 1

    raw_count = float(outputs["output_0"].reshape(-1)[0])

    if raw_count < 0 or not raw_count.is_integer():
        raise ValueError("Invalid detection count")

    count = int(raw_count)

    if count > min(len(boxes), len(scores), len(classes)):
        raise ValueError("Detection count exceeds output size")

    return (
        boxes[:count],
        scores[:count],
        classes[:count],
        latency,
    )


def evaluate(
    model_path,
    output_dir,
    samples,
    seed,
    threads,
    warmup_runs,
):
    model_path = Path(model_path)
    output_dir = Path(output_dir)

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    cv2.setNumThreads(1)

    coco = COCO(str(ANNOTATIONS_PATH))
    category_ids = set(coco.getCatIds())

    image_ids = select_evaluation_images(
        size=samples,
        seed=seed,
    )

    interpreter, input_details = load_model(
        model_path,
        threads,
    )

    runner = interpreter.get_signature_runner(
        "serving_default"
    )

    process = psutil.Process()

    detections = []
    latencies = []

    first_image = coco.loadImgs(image_ids[0])[0]

    image = cv2.imread(
        str(DATA_PATH / first_image["file_name"])
    )

    if image is None:
        raise ValueError("Cannot read warmup image")

    for _ in range(warmup_runs):
        detect(runner, input_details, image)

    for image_id in tqdm(
        image_ids,
        desc=f"Evaluating {model_path.name}",
    ):
        metadata = coco.loadImgs(image_id)[0]

        image = cv2.imread(
            str(DATA_PATH / metadata["file_name"])
        )

        if image is None:
            raise ValueError(
                f"Cannot read {metadata['file_name']}"
            )

        height, width = image.shape[:2]

        boxes, scores, classes, latency = detect(
            runner,
            input_details,
            image,
        )

        latencies.append(latency)

        for box, score, class_id in zip(
            boxes,
            scores,
            classes,
        ):
            class_id = int(class_id)

            if class_id not in category_ids:
                continue

            ymin, xmin, ymax, xmax = np.clip(
                box, 0, 1
            )

            if xmax <= xmin or ymax <= ymin:
                continue

            detections.append({
                "image_id": image_id,
                "category_id": class_id,
                "bbox": [
                    float(xmin * width),
                    float(ymin * height),
                    float((xmax - xmin) * width),
                    float((ymax - ymin) * height),
                ],
                "score": float(score),
            })

    if detections:
        predictions = coco.loadRes(detections)

        evaluator = COCOeval(
            coco,
            predictions,
            "bbox",
        )

        evaluator.params.imgIds = image_ids

        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()

        map_50_95 = float(evaluator.stats[0])
        map_50 = float(evaluator.stats[1])
        map_75 = float(evaluator.stats[2])

    else:
        map_50_95 = 0.0
        map_50 = 0.0
        map_75 = 0.0

    mean_latency = float(np.mean(latencies))

    metrics = {
        "model": model_path.name,
        "backend": "tflite-runtime",
        "sha256": hashlib.sha256(
            model_path.read_bytes()
        ).hexdigest(),
        "sample_size": len(image_ids),
        "seed": seed,
        "threads": threads,
        "warmup_runs": warmup_runs,
        "map_50_95": map_50_95,
        "map_50": map_50,
        "map_75": map_75,
        "mean_latency_ms": mean_latency,
        "p95_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "inference_fps": 1000 / mean_latency,
        "rss_mb": (
            process.memory_info().rss / 1024**2
        ),
        "peak_rss_mb": (
            resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss / 1024
        ),
        "model_size_mb": (
            model_path.stat().st_size / 1024**2
        ),
        "runtime_compatible": True,
    }

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifacts = {
        "metrics.json": metrics,
        "predictions.json": detections,
        "image_ids.json": image_ids,
    }

    for filename, content in artifacts.items():
        with (output_dir / filename).open("w") as file:
            json.dump(
                content,
                file,
                indent=2,
                allow_nan=False,
            )

    print(json.dumps(metrics, indent=2))
    print(f"Results saved to: {output_dir}")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an edge model candidate"
    )

    parser.add_argument(
        "--model",
        default="models/candidate/model.tflite",
    )

    parser.add_argument(
        "--output",
        default="outputs/candidate",
    )

    args = parser.parse_args()

    config = load_config()["evaluation"]

    evaluate(
        model_path=args.model,
        output_dir=args.output,
        samples=config["samples"],
        seed=config["seed"],
        threads=config["threads"],
        warmup_runs=config["warmup_runs"],
    )


if __name__ == "__main__":
    main()
