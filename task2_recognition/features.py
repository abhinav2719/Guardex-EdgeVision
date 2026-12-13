import json
from pathlib import Path

import cv2
import numpy as np

from .references import load_references


def normalize_histogram(histogram):
    histogram = histogram.flatten().astype(
        np.float32
    )

    total = histogram.sum()

    if total > 0:
        histogram /= total

    return histogram


def extract_color_features(image, mask):

    hsv = cv2.cvtColor(
        image, cv2.COLOR_BGR2HSV
    )

    lab = cv2.cvtColor(
        image, cv2.COLOR_BGR2LAB
    )

    # Hue is unreliable for dark or low-saturation pixels.
    valid_hue = (
        (mask > 0)
        & (hsv[:, :, 1] >= 30)
        & (hsv[:, :, 2] >= 30)
    ).astype(np.uint8) * 255

    hue_hist = cv2.calcHist(
        [hsv], [0], valid_hue,
        [18], [0, 180]
    )

    saturation_hist = cv2.calcHist(
        [hsv], [1], mask,
        [16], [0, 256]
    )

    value_hist = cv2.calcHist(
        [hsv], [2], mask,
        [16], [0, 256]
    )

    lab_pixels = lab[mask > 0].astype(
        np.float32
    )

    lab_mean = np.mean(
        lab_pixels, axis=0
    ) / 255.0

    lab_std = np.std(
        lab_pixels, axis=0
    ) / 255.0

    return {
        "hue_hist": normalize_histogram(
            hue_hist
        ),
        "saturation_hist": normalize_histogram(
            saturation_hist
        ),
        "value_hist": normalize_histogram(
            value_hist
        ),
        "lab_mean": lab_mean,
        "lab_std": lab_std,
        "valid_hue_fraction": float(
            np.count_nonzero(valid_hue)
            / np.count_nonzero(mask)
        )
    }


def extract_shape_features(mask):

    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise ValueError(
            "No valid contour found."
        )

    contour = max(
        contours,
        key=cv2.contourArea
    )

    area = cv2.contourArea(contour)

    perimeter = cv2.arcLength(
        contour, True
    )

    rect = cv2.minAreaRect(contour)

    width, height = rect[1]

    aspect_ratio = (
        max(width, height)
        / max(min(width, height), 1e-6)
    )

    hull = cv2.convexHull(contour)

    hull_area = cv2.contourArea(hull)

    solidity = area / max(
        hull_area, 1e-6
    )

    extent = area / max(
        width * height, 1e-6
    )

    circularity = (
        4 * np.pi * area
        / max(perimeter ** 2, 1e-6)
    )

    moments = cv2.moments(contour)

    hu_moments = cv2.HuMoments(
        moments
    ).flatten()

    # Log transform improves numerical stability.
    hu_moments = (
        -np.sign(hu_moments)
        * np.log10(
            np.abs(hu_moments) + 1e-12
        )
    )

    return {
        "aspect_ratio": float(aspect_ratio),
        "solidity": float(solidity),
        "extent": float(extent),
        "circularity": float(circularity),
        "hu_moments": hu_moments.astype(
            np.float32
        )
    }


def extract_texture_features(image, mask):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    gray_float = gray.astype(
        np.float32
    ) / 255.0

    # Reduce the influence of background boundaries.
    kernel = np.ones(
        (3, 3), dtype=np.uint8
    )

    inner_mask = cv2.erode(
        mask, kernel, iterations=1
    )

    if np.count_nonzero(inner_mask) < 10:
        inner_mask = mask

    valid_pixels = gray_float[
        inner_mask > 0
    ]

    gradient_x = cv2.Sobel(
        gray_float, cv2.CV_32F,
        1, 0, ksize=3
    )

    gradient_y = cv2.Sobel(
        gray_float, cv2.CV_32F,
        0, 1, ksize=3
    )

    gradient = cv2.magnitude(
        gradient_x, gradient_y
    )

    gradient_pixels = gradient[
        inner_mask > 0
    ]

    return {
        "intensity_mean": float(
            np.mean(valid_pixels)
        ),
        "intensity_std": float(
            np.std(valid_pixels)
        ),
        "gradient_mean": float(
            np.mean(gradient_pixels)
        ),
        "gradient_std": float(
            np.std(gradient_pixels)
        )
    }


def extract_features(image, mask):

    if image is None or mask is None:
        raise ValueError(
            "Invalid image or mask."
        )

    if image.shape[:2] != mask.shape:
        raise ValueError(
            "Image and mask dimensions differ."
        )

    mask = (
        mask > 0
    ).astype(np.uint8) * 255

    if np.count_nonzero(mask) < 10:
        raise ValueError(
            "Insufficient foreground pixels."
        )

    return {
        "color": extract_color_features(
            image, mask
        ),
        "shape": extract_shape_features(
            mask
        ),
        "texture": extract_texture_features(
            image, mask
        )
    }


def make_serializable(value):

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, dict):
        return {
            key: make_serializable(item)
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            make_serializable(item)
            for item in value
        ]

    return value


def extract_reference_features():

    references = load_references()

    if not references:
        raise ValueError(
            "No references registered."
        )

    descriptors = []

    for reference in references:

        features = extract_features(
            reference["image_data"],
            reference["mask_data"]
        )

        descriptors.append({
            "category": reference["category"],
            "instance_id": reference["instance_id"],
            "features": features
        })

    return descriptors


def main():

    descriptors = extract_reference_features()

    output_dir = Path(
        "assets/output/task2"
    )

    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    output_path = (
        output_dir / "reference_features.json"
    )

    output_path.write_text(
        json.dumps(
            make_serializable(descriptors),
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("=" * 60)
    print("CLASSICAL FEATURE EXTRACTION")
    print("=" * 60)

    for descriptor in descriptors:

        features = descriptor["features"]

        print(
            f"\nCategory: {descriptor['category']}"
        )

        print(
            f"Reference ID: "
            f"{descriptor['instance_id']}"
        )

        print(
            "LAB mean:",
            features["color"]["lab_mean"]
        )

        print(
            "Aspect ratio:",
            round(
                features["shape"]["aspect_ratio"],
                3
            )
        )

        print(
            "Solidity:",
            round(
                features["shape"]["solidity"],
                3
            )
        )

        print(
            "Intensity mean:",
            round(
                features["texture"]["intensity_mean"],
                3
            )
        )

        print(
            "Hu moments:",
            len(
                features["shape"]["hu_moments"]
            )
        )

    print("\n" + "=" * 60)

    print(
        f"Total reference descriptors: "
        f"{len(descriptors)}"
    )

    print(f"Saved: {output_path}")

    print("=" * 60)


if __name__ == "__main__":
    main()