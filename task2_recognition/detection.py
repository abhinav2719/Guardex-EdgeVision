from pathlib import Path

import cv2
import numpy as np

from .config import CONFIG
from .preprocessing import load_image, preprocess_image
from .segmentation import segment_foreground


def detect_instances(mask):
    height, width = mask.shape
    image_area = height * width

    min_area = image_area * CONFIG.min_area_ratio
    max_area = image_area * CONFIG.max_area_ratio

    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    instances = []

    
    for contour in contours:
            

        # Reject contours touching the image boundary
        x, y, w, h = cv2.boundingRect(contour)

        border_margin = 2

                # Reject long background boundaries while
        # retaining objects near image edges.
        x, y, w, h = cv2.boundingRect(contour)

        border_margin = 2

        touches_border = (
            x <= border_margin
            or y <= border_margin
            or x + w >= width - border_margin
            or y + h >= height - border_margin
        )

        horizontal_boundary = (
            w > 0.30 * width
            and w / max(h, 1) > 8.0
        )

        vertical_boundary = (
            h > 0.30 * height
            and h / max(w, 1) > 8.0
        )

        if touches_border and (
            horizontal_boundary or vertical_boundary
        ):
            continue

        area = cv2.contourArea(contour)

        

        if not min_area <= area <= max_area:
            continue

        rect = cv2.minAreaRect(contour)

        center, dimensions, angle = rect
        rect_width, rect_height = dimensions

        if min(rect_width, rect_height) <= 0:
            continue

        # Reject small background fragments
        object_length = max(rect_width, rect_height)

        min_object_length = 0.15 * max(height, width)

        if object_length < min_object_length:
            continue

        # Reject excessively thin background lines
        object_thickness = min(rect_width, rect_height)

        if object_thickness < 0.008 * min(height, width):
            continue

        aspect_ratio = (
            max(rect_width, rect_height)
            / min(rect_width, rect_height)
        )

        if not (
            CONFIG.min_aspect_ratio
            <= aspect_ratio
            <= CONFIG.max_aspect_ratio
        ):
            continue

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)

        if hull_area <= 0:
            continue

        solidity = area / hull_area

        if solidity < CONFIG.min_solidity:
            continue

        box = cv2.boxPoints(rect)
        box = np.round(box).astype(np.int32)

        x, y, w, h = cv2.boundingRect(contour)

        instance_mask = np.zeros_like(mask)

        cv2.drawContours(
            instance_mask,
            [contour],
            -1,
            255,
            thickness=cv2.FILLED
        )

        instance_mask = cv2.bitwise_and(
            instance_mask, mask
        )

        instances.append({
            "contour": contour,
            "center": (
                float(center[0]),
                float(center[1])
            ),
            "area": float(area),
            "aspect_ratio": float(aspect_ratio),
            "solidity": float(solidity),
            "angle": float(angle),
            "rotated_box": box,
            "bounding_box": (x, y, w, h),
            "mask": instance_mask
        })

    # Stable ordering for instance IDs
    instances.sort(
        key=lambda item: (
            item["center"][1],
            item["center"][0]
        )
    )

    for index, instance in enumerate(
        instances, start=1
    ):
        instance["id"] = index

    return instances


def draw_detections(image, instances):
    output = image.copy()

    for instance in instances:

        box = instance["rotated_box"]

        cv2.polylines(
            output,
            [box],
            True,
            (0, 200, 0),
            2,
            cv2.LINE_AA
        )

        cx, cy = map(
            int, instance["center"]
        )

        cv2.circle(
            output,
            (cx, cy),
            4,
            (0, 0, 255),
            -1
        )

        label = f"ID {instance['id']}"

        x, y, w, h = instance["bounding_box"]

        text_position = (
            max(0, x),
            max(20, y - 8)
        )

        cv2.putText(
            output,
            label,
            text_position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA
        )

        cv2.putText(
            output,
            label,
            text_position,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    cv2.rectangle(
        output,
        (0, 0),
        (min(360, output.shape[1]), 45),
        (30, 30, 30),
        -1
    )

    cv2.putText(
        output,
        f"Detected objects: {len(instances)}",
        (12, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    return output


if __name__ == "__main__":

    image = load_image(
        "assets/input/pens_normal.jpg"
    )

    preprocessed = preprocess_image(image)

    segmentation = segment_foreground(
        preprocessed
    )

    instances = detect_instances(
        segmentation["final_mask"]
    )

    annotated = draw_detections(
        preprocessed["resized"],
        instances
    )

    output_dir = Path("assets/output/task2")
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    cv2.imwrite(
        str(output_dir / "pens_detected.jpg"),
        annotated
    )

    # Save individual detected object crops
    crop_dir = output_dir / "instances"
    crop_dir.mkdir(
        parents=True, exist_ok=True
    )

    for instance in instances:

        x, y, w, h = instance["bounding_box"]

        crop = preprocessed["resized"][
            y:y+h, x:x+w
        ]

        crop_mask = instance["mask"][
            y:y+h, x:x+w
        ]

        cv2.imwrite(
            str(
                crop_dir /
                f"pen_{instance['id']:02d}.png"
            ),
            crop
        )

        cv2.imwrite(
            str(
                crop_dir /
                f"pen_{instance['id']:02d}_mask.png"
            ),
            crop_mask
        )

    print("=" * 60)
    print("INDIVIDUAL INSTANCE DETECTION")
    print("=" * 60)

    print(
        f"Total detected objects: {len(instances)}"
    )

    for instance in instances:

        print(
            f"ID {instance['id']:02d} | "
            f"Area: {instance['area']:.1f} | "
            f"Aspect ratio: "
            f"{instance['aspect_ratio']:.2f} | "
            f"Solidity: "
            f"{instance['solidity']:.2f}"
        )

    print("=" * 60)
    print("Output: assets/output/task2/pens_detected.jpg")
    print("=" * 60)