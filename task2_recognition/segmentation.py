from pathlib import Path

import cv2
import numpy as np

from .config import CONFIG
from .preprocessing import load_image, preprocess_image


def estimate_background(lab_image):
    height, width = lab_image.shape[:2]

    border_size = max(
        5, int(min(height, width) * 0.03)
    )

    border_pixels = np.concatenate([
        lab_image[:border_size, :].reshape(-1, 3),
        lab_image[-border_size:, :].reshape(-1, 3),
        lab_image[:, :border_size].reshape(-1, 3),
        lab_image[:, -border_size:].reshape(-1, 3)
    ], axis=0)

    background = np.median(
        border_pixels, axis=0
    )

    return background.astype(np.float32)


def create_foreground_mask(
    lab_image, background_color
):
    lab_float = lab_image.astype(np.float32)

    distance = np.linalg.norm(
        lab_float - background_color,
        axis=2
    )

    bgr = cv2.cvtColor(
        lab_image, cv2.COLOR_LAB2BGR
    )

    hsv = cv2.cvtColor(
        bgr, cv2.COLOR_BGR2HSV
    )

    saturation = hsv[:, :, 1]
    brightness = hsv[:, :, 2]

    # Detect dark foreground objects
    dark_mask = brightness < 115

    # Detect strongly coloured foreground objects
    color_mask = (
        (saturation > 65)
        & (brightness > 40)
    )

    # Combine intensity and colour information
    foreground = (
        (dark_mask | color_mask)
        & (distance > 20)
    )

    mask = foreground.astype(np.uint8) * 255

    return mask, distance

def clean_mask(mask):

    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    cleaned = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        close_kernel,
        iterations=2
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_OPEN,
        open_kernel,
        iterations=1
    )

    return cleaned


def remove_small_components(mask):
    height, width = mask.shape

    min_area = max(
        20,
        int(height * width * CONFIG.min_area_ratio)
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
    )

    filtered = np.zeros_like(mask)

    retained = 0

    for label in range(1, count):
        area = stats[label, cv2.CC_STAT_AREA]

        if area >= min_area:
            filtered[labels == label] = 255
            retained += 1

    return filtered, retained


def segment_foreground(preprocessed):
    lab_image = preprocessed["lab"]

    background = estimate_background(
        lab_image
    )

    raw_mask, distance = create_foreground_mask(
        lab_image, background
    )

    cleaned_mask = clean_mask(raw_mask)

    final_mask, component_count = (
        remove_small_components(cleaned_mask)
    )

    foreground = cv2.bitwise_and(
        preprocessed["resized"],
        preprocessed["resized"],
        mask=final_mask
    )

    return {
        "background_color": background,
        "distance_map": distance,
        "raw_mask": raw_mask,
        "cleaned_mask": cleaned_mask,
        "final_mask": final_mask,
        "foreground": foreground,
        "component_count": component_count
    }


def save_segmentation_outputs(
    results, output_dir
):
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    cv2.imwrite(
        str(output_dir / "raw_mask.png"),
        results["raw_mask"]
    )

    cv2.imwrite(
        str(output_dir / "cleaned_mask.png"),
        results["cleaned_mask"]
    )

    cv2.imwrite(
        str(output_dir / "foreground_mask.png"),
        results["final_mask"]
    )

    cv2.imwrite(
        str(output_dir / "foreground.png"),
        results["foreground"]
    )

    distance_normalized = cv2.normalize(
        results["distance_map"],
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    cv2.imwrite(
        str(output_dir / "distance_map.png"),
        distance_normalized
    )


if __name__ == "__main__":
    image = load_image(
        "assets/input/pens_normal.jpg"
    )

    preprocessed = preprocess_image(image)

    results = segment_foreground(preprocessed)

    save_segmentation_outputs(
        results,
        "assets/output/task2"
    )

    print("=" * 50)
    print("FOREGROUND SEGMENTATION COMPLETED")
    print("=" * 50)

    print(
        "Estimated background LAB:",
        results["background_color"]
    )

    print(
        "Foreground components:",
        results["component_count"]
    )

    foreground_percentage = (
        np.count_nonzero(results["final_mask"])
        / results["final_mask"].size
        * 100
    )

    print(
        f"Foreground coverage: "
        f"{foreground_percentage:.2f}%"
    )

    print("Output: assets/output/task2")
    print("=" * 50)