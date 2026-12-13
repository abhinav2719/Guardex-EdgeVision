from pathlib import Path
from collections import Counter
import json

import cv2
import numpy as np

from .config import CONFIG
from .features import (
    extract_features,
    extract_reference_features,
    make_serializable
)


def histogram_similarity(hist1, hist2):

    hist1 = np.asarray(
        hist1, dtype=np.float32
    ).flatten()

    hist2 = np.asarray(
        hist2, dtype=np.float32
    ).flatten()

    if hist1.sum() == 0 and hist2.sum() == 0:
        return 1.0

    if hist1.sum() == 0 or hist2.sum() == 0:
        return 0.0

    distance = cv2.compareHist(
        hist1,
        hist2,
        cv2.HISTCMP_BHATTACHARYYA
    )

    return float(
        np.clip(1.0 - distance, 0, 1)
    )


def color_similarity(features1, features2):

    hue = histogram_similarity(
        features1["hue_hist"],
        features2["hue_hist"]
    )

    saturation = histogram_similarity(
        features1["saturation_hist"],
        features2["saturation_hist"]
    )

    value = histogram_similarity(
        features1["value_hist"],
        features2["value_hist"]
    )

    lab_distance = np.linalg.norm(
        np.asarray(features1["lab_mean"])
        - np.asarray(features2["lab_mean"])
    )

    lab_similarity = np.exp(
        -4.0 * lab_distance
    )

    lab_std_distance = np.linalg.norm(
        np.asarray(features1["lab_std"])
        - np.asarray(features2["lab_std"])
    )

    lab_std_similarity = np.exp(
        -4.0 * lab_std_distance
    )

    hue_reliability = min(
        features1["valid_hue_fraction"],
        features2["valid_hue_fraction"]
    )

    hue_weight = 0.20 * hue_reliability

    score = (
        hue_weight * hue
        + 0.25 * saturation
        + 0.20 * value
        + (0.45 - hue_weight) * lab_similarity
        + 0.10 * lab_std_similarity
    )

    return float(np.clip(score, 0, 1))


def shape_similarity(features1, features2):

    aspect1 = features1["aspect_ratio"]
    aspect2 = features2["aspect_ratio"]

    aspect_score = (
        min(aspect1, aspect2)
        / max(aspect1, aspect2, 1e-6)
    )

    solidity_score = 1.0 - min(
        abs(
            features1["solidity"]
            - features2["solidity"]
        ),
        1.0
    )

    extent_score = 1.0 - min(
        abs(
            features1["extent"]
            - features2["extent"]
        ),
        1.0
    )

    circularity_score = 1.0 - min(
        abs(
            features1["circularity"]
            - features2["circularity"]
        ),
        1.0
    )

    hu1 = np.asarray(
        features1["hu_moments"]
    )

    hu2 = np.asarray(
        features2["hu_moments"]
    )

    hu_distance = np.mean(
        np.abs(hu1 - hu2)
    )

    hu_score = np.exp(
        -0.2 * hu_distance
    )

    score = (
        0.35 * aspect_score
        + 0.20 * solidity_score
        + 0.15 * extent_score
        + 0.10 * circularity_score
        + 0.20 * hu_score
    )

    return float(np.clip(score, 0, 1))


def texture_similarity(features1, features2):

    keys = [
        "intensity_mean",
        "intensity_std",
        "gradient_mean",
        "gradient_std"
    ]

    vector1 = np.array([
        features1[key] for key in keys
    ])

    vector2 = np.array([
        features2[key] for key in keys
    ])

    distance = np.linalg.norm(
        vector1 - vector2
    )

    return float(
        np.exp(-2.0 * distance)
    )


def compare_features(features1, features2):

    color = color_similarity(
        features1["color"],
        features2["color"]
    )

    shape = shape_similarity(
        features1["shape"],
        features2["shape"]
    )

    texture = texture_similarity(
        features1["texture"],
        features2["texture"]
    )

    weights = np.array([
        CONFIG.color_weight,
        CONFIG.shape_weight,
        CONFIG.texture_weight
    ], dtype=np.float32)

    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Invalid feature weights.")

    weights /= weights.sum()

    total = (
        weights[0] * color
        + weights[1] * shape
        + weights[2] * texture
    )

    return {
        "similarity": float(total),
        "color_similarity": color,
        "shape_similarity": shape,
        "texture_similarity": texture
    }


def classify_instance(features, references):

    if not references:
        raise ValueError(
            "No registered references available."
        )

    category_scores = {}

    for reference in references:

        result = compare_features(
            features,
            reference["features"]
        )

        category = reference["category"]

        candidate = {
            "category": category,
            "reference_id": reference["instance_id"],
            **result
        }

        if (
            category not in category_scores
            or candidate["similarity"]
            > category_scores[category]["similarity"]
        ):
            category_scores[category] = candidate

    matches = sorted(
        category_scores.values(),
        key=lambda item: item["similarity"],
        reverse=True
    )

    best = matches[0]

    label = best["category"]

    if best["similarity"] < CONFIG.unknown_threshold:
        label = "Unknown"

    second_score = (
        matches[1]["similarity"]
        if len(matches) > 1
        else 0.0
    )

    return {
        "label": label,
        "similarity": best["similarity"],
        "matched_reference_id": best["reference_id"],
        "similarity_margin": float(
            best["similarity"] - second_score
        ),
        "color_similarity": best["color_similarity"],
        "shape_similarity": best["shape_similarity"],
        "texture_similarity": best["texture_similarity"],
        "all_matches": matches
    }


def main():

    instance_dir = Path(
        "assets/output/task2/instances"
    )

    output_dir = Path(
        "assets/output/task2"
    )

    references = extract_reference_features()

    reference_ids = {
        reference["instance_id"]
        for reference in references
    }

    predictions = []

    print("=" * 75)
    print("REFERENCE-BASED INSTANCE CLASSIFICATION")
    print("=" * 75)

    for crop_path in sorted(
        instance_dir.glob("pen_*.png")
    ):

        if crop_path.stem.endswith("_mask"):
            continue

        instance_id = int(
            crop_path.stem.split("_")[-1]
        )

        mask_path = instance_dir / (
            f"pen_{instance_id:02d}_mask.png"
        )

        image = cv2.imread(
            str(crop_path)
        )

        mask = cv2.imread(
            str(mask_path),
            cv2.IMREAD_GRAYSCALE
        )

        features = extract_features(
            image, mask
        )

        result = classify_instance(
            features, references
        )

        prediction = {
            "instance_id": instance_id,
            "is_reference": instance_id in reference_ids,
            **result
        }

        predictions.append(prediction)

        reference_marker = (
            " [Reference]"
            if prediction["is_reference"]
            else ""
        )

        print(
            f"ID {instance_id:02d} | "
            f"{result['label']:12s} | "
            f"Similarity: {result['similarity']:.4f} | "
            f"Margin: {result['similarity_margin']:.4f}"
            f"{reference_marker}"
        )

    counts = Counter(
        item["label"]
        for item in predictions
    )

    output = {
        "total_instances": len(predictions),
        "category_counts": dict(counts),
        "reference_instances": sum(
            item["is_reference"]
            for item in predictions
        ),
        "non_reference_instances": sum(
            not item["is_reference"]
            for item in predictions
        ),
        "predictions": predictions
    }

    output_path = (
        output_dir / "classification_results.json"
    )

    output_path.write_text(
        json.dumps(
            make_serializable(output),
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 75)
    print("CLASSIFICATION SUMMARY")
    print("=" * 75)

    for category, count in sorted(counts.items()):
        print(f"{category}: {count}")

    print(
        f"Total instances: {len(predictions)}"
    )

    print(
        "Non-reference instances:",
        output["non_reference_instances"]
    )

    print(f"Results saved: {output_path}")
    print("=" * 75)


if __name__ == "__main__":
    main()