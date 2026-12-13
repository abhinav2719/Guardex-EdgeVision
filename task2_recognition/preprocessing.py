from pathlib import Path

import cv2
import numpy as np

from .config import CONFIG


def load_image(image_path):
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(
            f"Unable to read image: {path}"
        )

    return image


def resize_image(image, max_dimension=1600):
    height, width = image.shape[:2]

    scale = min(
        1.0,
        max_dimension / max(height, width)
    )

    if scale == 1.0:
        return image.copy(), scale

    resized = cv2.resize(
        image,
        (
            max(1, int(width * scale)),
            max(1, int(height * scale))
        ),
        interpolation=cv2.INTER_AREA
    )

    return resized, scale


def normalize_illumination(image):
    lab = cv2.cvtColor(
        image, cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced_l = clahe.apply(l)

    enhanced_lab = cv2.merge(
        (enhanced_l, a, b)
    )

    return cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2BGR
    )


def preprocess_image(image):
    resized, scale = resize_image(
        image,
        CONFIG.max_image_dimension
    )

    blurred = cv2.GaussianBlur(
        resized,
        (
            CONFIG.gaussian_kernel,
            CONFIG.gaussian_kernel
        ),
        0
    )

    hsv = cv2.cvtColor(
        blurred, cv2.COLOR_BGR2HSV
    )

    lab = cv2.cvtColor(
        blurred, cv2.COLOR_BGR2LAB
    )

    gray = cv2.cvtColor(
        blurred, cv2.COLOR_BGR2GRAY
    )

    normalized = normalize_illumination(
        blurred
    )

    return {
        "original": image,
        "resized": resized,
        "blurred": blurred,
        "normalized": normalized,
        "hsv": hsv,
        "lab": lab,
        "gray": gray,
        "scale": scale
    }


def save_preprocessing_outputs(
    results, output_dir
):
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    for name in [
        "resized",
        "blurred",
        "normalized",
        "gray"
    ]:
        cv2.imwrite(
            str(output_dir / f"{name}.png"),
            results[name]
        )


if __name__ == "__main__":
    image = load_image(
        "assets/input/pens_normal.jpg"
    )

    results = preprocess_image(image)

    save_preprocessing_outputs(
        results,
        "assets/output/task2"
    )

    print("Preprocessing completed successfully.")
    print("Original dimensions:", image.shape)
    print(
        "Resized dimensions:",
        results["resized"].shape
    )
    print("Scale factor:", results["scale"])
    print("Output: assets/output/task2")