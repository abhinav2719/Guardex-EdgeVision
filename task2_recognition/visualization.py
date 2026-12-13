import cv2
import numpy as np


def draw_label(image, text, x, y, color):

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1

    (tw, th), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )

    height, width = image.shape[:2]

    x = max(0, min(x, width - tw - 12))
    y = max(th + 12, min(y, height - baseline - 5))

    cv2.rectangle(
        image,
        (x, y - th - 9),
        (x + tw + 10, y + baseline),
        color,
        -1
    )

    cv2.putText(
        image,
        text,
        (x + 5, y - 3),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


def create_annotated_image(results):

    image = results["image"].copy()

    palette = [
        (180, 110, 35),
        (65, 145, 55),
        (180, 65, 160),
        (40, 150, 200)
    ]

    categories = sorted(
        results["category_counts"]
    )

    colors = {
        category: palette[i % len(palette)]
        for i, category in enumerate(categories)
    }

    colors["Unknown"] = (40, 100, 220)

    for prediction in results["predictions"]:

        label = prediction["label"]

        color = colors[label]

        box = np.array(
            prediction["rotated_box"],
            dtype=np.int32
        )

        cv2.polylines(
            image,
            [box],
            True,
            color,
            3,
            cv2.LINE_AA
        )

        cx, cy = map(
            int, prediction["center"]
        )

        cv2.circle(
            image,
            (cx, cy),
            4,
            color,
            -1
        )

        text = (
            f"#{prediction['instance_id']:02d} "
            f"{label} | "
            f"{prediction['similarity']:.2f}"
        )

        x, y, w, h = prediction["bounding_box"]

        draw_label(
            image,
            text,
            x,
            y - 5,
            color
        )

    height, width = image.shape[:2]

    header_height = 105
    footer_height = 55 + 28 * len(categories)

    canvas = np.full(
        (
            height + header_height + footer_height,
            width,
            3
        ),
        (25, 29, 36),
        dtype=np.uint8
    )

    canvas[
        header_height:header_height + height
    ] = image

    cv2.putText(
        canvas,
        "GUARDEX EDGEVISION",
        (25, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.putText(
        canvas,
        "TASK 02 | CLASSICAL INSTANCE RECOGNITION",
        (25, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (190, 200, 215),
        1,
        cv2.LINE_AA
    )

    footer_y = header_height + height

    cv2.putText(
        canvas,
        f"TOTAL DETECTED: {results['total_instances']}",
        (25, footer_y + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    for i, category in enumerate(categories):

        count = results["category_counts"][category]

        y = footer_y + 65 + i * 28

        cv2.rectangle(
            canvas,
            (25, y - 15),
            (40, y),
            colors[category],
            -1
        )

        cv2.putText(
            canvas,
            f"{category}: {count}",
            (55, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (230, 235, 240),
            1,
            cv2.LINE_AA
        )

    latency = results["timings"]["total_processing_ms"]

    performance_text = (
        f"Processing: {latency:.1f} ms | CPU"
    )

    cv2.putText(
        canvas,
        performance_text,
        (max(25, width - 440), footer_y + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (100, 220, 160),
        1,
        cv2.LINE_AA
    )

    return canvas