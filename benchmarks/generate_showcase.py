import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "assets" / "showcase"
OUTPUT.mkdir(parents=True, exist_ok=True)

FONT = cv2.FONT_HERSHEY_SIMPLEX

BACKGROUND = (35, 26, 18)
PANEL = (55, 44, 33)
WHITE = (245, 245, 245)
MUTED = (190, 180, 170)
GREEN = (130, 210, 55)
BLUE = (240, 165, 65)
ORANGE = (60, 170, 245)


def text(image, value, position, scale=0.7,
         color=WHITE, thickness=1):

    cv2.putText(
        image, str(value), position,
        FONT, scale, color, thickness,
        cv2.LINE_AA
    )


def save(name, image):

    path = OUTPUT / name

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Failed to save {path}")

    print(f"Created: {path.name}")


def extract_frame(video_name, fraction=0.5):

    path = ROOT / "assets" / "output" / video_name

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {path}")

    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    cap.set(
        cv2.CAP_PROP_POS_FRAMES,
        int(max(0, count - 1) * fraction)
    )

    success, frame = cap.read()
    cap.release()

    if not success:
        raise RuntimeError(f"Cannot read {path}")

    return frame


def fit_image(image, width, height):

    h, w = image.shape[:2]

    scale = min(width / w, height / h)

    resized = cv2.resize(
        image,
        (int(w * scale), int(h * scale)),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.full(
        (height, width, 3),
        BACKGROUND,
        dtype=np.uint8
    )

    rh, rw = resized.shape[:2]

    x = (width - rw) // 2
    y = (height - rh) // 2

    canvas[y:y + rh, x:x + rw] = resized

    return canvas


def conveyor_showcase():

    frame = extract_frame(
        "normal_annotated.mp4", 0.65
    )

    save("conveyor_monitoring.jpg", frame)


def edge_case_gallery():

    scenarios = [
        ("Touching Objects", "touching"),
        ("Variable Speed", "variable_speed"),
        ("Changing Illumination", "lighting"),
        ("Empty Conveyor", "empty_belt"),
        ("Stop-Start Operation", "stop_start"),
        ("Object Slip", "object_slip")
    ]

    canvas = np.full(
        (1320, 1440, 3),
        BACKGROUND,
        dtype=np.uint8
    )

    text(
        canvas,
        "CONVEYOR INTELLIGENCE",
        (40, 55), 1.15, WHITE, 2
    )

    text(
        canvas,
        "Synthetic scenario validation",
        (40, 90), 0.65, MUTED
    )

    for i, (label, name) in enumerate(scenarios):

        row, col = divmod(i, 2)

        x = 30 + col * 710
        y = 120 + row * 395

        frame = extract_frame(
            f"{name}_annotated.mp4"
        )

        panel = fit_image(frame, 680, 345)

        canvas[y:y + 345, x:x + 680] = panel

        text(
            canvas, label,
            (x + 10, y + 375),
            0.75, WHITE, 2
        )

    save("conveyor_edge_cases.jpg", canvas)


def recognition_comparison():

    original = cv2.imread(
        str(ROOT / "assets/input/pens_normal.jpg")
    )

    annotated = cv2.imread(
        str(
            ROOT /
            "assets/output/task2/pens_annotated.jpg"
        )
    )

    if original is None or annotated is None:
        raise RuntimeError(
            "Recognition images are missing"
        )

    canvas = np.full(
        (900, 1440, 3),
        BACKGROUND,
        dtype=np.uint8
    )

    text(
        canvas,
        "CLASSICAL INSTANCE RECOGNITION",
        (40, 55), 1.05, WHITE, 2
    )

    text(
        canvas,
        "Original photograph",
        (40, 115), 0.75, MUTED
    )

    text(
        canvas,
        "Detected and classified instances",
        (740, 115), 0.75, MUTED
    )

    canvas[140:800, 30:710] = fit_image(
        original, 680, 660
    )

    canvas[140:800, 730:1410] = fit_image(
        annotated, 680, 660
    )

    text(
        canvas,
        "10 objects | 5 Black Pens | 5 Blue Pens",
        (40, 855), 0.85, GREEN, 2
    )

    save("recognition_comparison.jpg", canvas)


def load_results():

    path = ROOT / "benchmarks/task1_summary.json"

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def fps_chart(results):

    canvas = np.full(
        (850, 1400, 3),
        BACKGROUND,
        dtype=np.uint8
    )

    text(
        canvas,
        "CORE PROCESSING THROUGHPUT",
        (45, 60), 1.15, WHITE, 2
    )

    text(
        canvas,
        "Synthetic conveyor benchmarks",
        (45, 100), 0.65, MUTED
    )

    x_start = 320
    chart_width = 930
    max_fps = 60

    target_x = int(
        x_start + chart_width * 30 / max_fps
    )

    for i, scenario in enumerate(
        results["scenarios"]
    ):

        y = 155 + i * 75

        name = scenario["scenario"].replace(
            "_", " "
        ).title()

        fps = scenario["fps"]

        text(canvas, name, (45, y + 25))

        cv2.rectangle(
            canvas,
            (x_start, y),
            (x_start + chart_width, y + 35),
            PANEL, -1
        )

        bar_width = int(
            chart_width * fps / max_fps
        )

        cv2.rectangle(
            canvas,
            (x_start, y),
            (x_start + bar_width, y + 35),
            GREEN, -1
        )

        text(
            canvas, f"{fps:.2f}",
            (x_start + bar_width + 15, y + 27),
            0.65, WHITE
        )

    cv2.line(
        canvas,
        (target_x, 135),
        (target_x, 735),
        ORANGE, 3
    )

    text(
        canvas,
        "30 FPS input rate",
        (target_x - 90, 125),
        0.55, ORANGE
    )

    total = results["totals"]["fps"]

    text(
        canvas,
        f"Overall processing: {total:.2f} FPS",
        (45, 805), 0.9, GREEN, 2
    )

    save("processing_fps.jpg", canvas)


def speed_error_chart(results):

    canvas = np.full(
        (900, 1440, 3),
        BACKGROUND,
        dtype=np.uint8
    )

    text(
        canvas,
        "SPEED ESTIMATION ACCURACY",
        (40, 60), 1.1, WHITE, 2
    )

    text(
        canvas,
        "Mean absolute error in m/s | Lower is better",
        (40, 100), 0.65, MUTED
    )

    x_start = 320
    chart_width = 900
    max_error = 0.035

    cv2.rectangle(
        canvas, (850, 120), (875, 140),
        BLUE, -1
    )

    text(
        canvas, "Belt speed",
        (890, 140), 0.6
    )

    cv2.rectangle(
        canvas, (1090, 120), (1115, 140),
        ORANGE, -1
    )

    text(
        canvas, "Object speed",
        (1130, 140), 0.6
    )

    for i, scenario in enumerate(
        results["scenarios"]
    ):

        y = 180 + i * 80

        name = scenario["scenario"].replace(
            "_", " "
        ).title()

        text(canvas, name, (40, y + 25))

        metrics = [
            (scenario["belt_mae"], BLUE),
            (scenario["object_mae"], ORANGE)
        ]

        for j, (value, color) in enumerate(metrics):

            bar_y = y + j * 28

            if value is None:

                text(
                    canvas, "N/A",
                    (x_start, bar_y + 17),
                    0.5, MUTED
                )

                continue

            width = int(
                chart_width * value / max_error
            )

            cv2.rectangle(
                canvas,
                (x_start, bar_y),
                (x_start + width, bar_y + 20),
                color, -1
            )

            text(
                canvas, f"{value:.4f}",
                (x_start + width + 12, bar_y + 17),
                0.55
            )

    totals = results["totals"]

    text(
        canvas,
        f"Belt MAE: {totals['belt_mae']:.4f} m/s"
        f"    |    Object MAE: {totals['object_mae']:.4f} m/s",
        (40, 865), 0.75, GREEN, 2
    )

    save("speed_accuracy.jpg", canvas)


def main():

    print("GUARDEX EDGEVISION - SHOWCASE GENERATOR")

    results = load_results()

    conveyor_showcase()
    edge_case_gallery()
    recognition_comparison()
    fps_chart(results)
    speed_error_chart(results)

    print("\nAll showcase assets generated.")


if __name__ == "__main__":
    main()
