import cv2
import tensorflow as tf

from src.official_inference import preprocess

from src.utils.data import (
    DATA_PATH,
    load_images,
    select_calibration_images,
)


def quantize(
    model_path,
    precision="int8",
    calibration_size=100,
    calibration_seed=42,
):
    converter = tf.lite.TFLiteConverter.from_saved_model(
        str(model_path)
    )

    converter.allow_custom_ops = True

    calibration_ids = []

    if precision == "fp32":
        converter.optimizations = []

        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]

    elif precision == "fp16":
        converter.optimizations = [
            tf.lite.Optimize.DEFAULT
        ]

        converter.target_spec.supported_types = [
            tf.float16
        ]

        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]

    elif precision == "int8":
        calibration_ids = select_calibration_images(
            calibration_size,
            calibration_seed,
        )

        images = load_images()

        def representative_dataset():
            for image_id in calibration_ids:
                image_path = DATA_PATH / images[image_id]

                image = cv2.imread(str(image_path))

                if image is None:
                    raise ValueError(
                        f"Cannot read {image_path}"
                    )

                yield {"input": preprocess(image)}

        converter.optimizations = [
            tf.lite.Optimize.DEFAULT
        ]

        converter.representative_dataset = (
            representative_dataset
        )

        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8
        ]

        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.float32

    else:
        raise ValueError(
            f"Unsupported precision: {precision}"
        )

    print(f"Converting model to {precision.upper()}...")

    model = converter.convert()

    return model, calibration_ids
