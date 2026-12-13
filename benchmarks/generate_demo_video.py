from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "assets" / "output"

OUTPUT_DIR = Path(r"D:\Guardex-Submission")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Abhinav_Task1_Demonstration.mp4"

WIDTH = 1280
HEIGHT = 720
FPS = 30

FONT = cv2.FONT_HERSHEY_SIMPLEX

BACKGROUND = (35, 26, 18)
WHITE = (245, 245, 245)
MUTED = (190, 185, 180)
GREEN = (130, 220, 70)
BLUE = (245, 175, 70)

SCENARIOS = [
    (
        "normal",
        "01 | NORMAL OPERATION",
        "Object counting, tracking and speed estimation"
    ),
    (
        "touching",
        "02 | TOUCHING OBJECTS",
        "Separating adjacent object instances"
    ),
    (
        "uneven_spacing",
        "03 | UNEVEN SPACING",
        "Counting objects with irregular arrival intervals"
    ),
    (
        "variable_speed",
        "04 | VARIABLE BELT SPEED",
        "Independent conveyor motion estimation"
    ),
    (
        "stop_start",
        "05 | STOP-START OPERATION",
        "Detecting conveyor motion transitions"
    ),
    (
        "empty_belt",
        "06 | EMPTY CONVEYOR",
        "Belt speed estimation without objects"
    ),
    (
        "lighting",
        "07 | CHANGING ILLUMINATION",
        "Detection under simulated lighting variations"
    ),
    (
        "object_slip",
        "08 | OBJECT SLIP",
        "Distinguishing object speed from belt speed"
    ),
]


def blank_frame():

    return np.full(
        (HEIGHT, WIDTH, 3),
        BACKGROUND,
        dtype=np.uint8
    )


def draw_text(frame, text, x, y,
              scale=0.8, color=WHITE, thickness=1):

    cv2.putText(
        frame,
        text,
        (x, y),
        FONT,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


def write_static(writer, frame, seconds):

    for _ in range(int(seconds * FPS)):
        writer.write(frame)


def introduction(writer):

    frame = blank_frame()

    cv2.rectangle(
        frame, (55, 80), (65, 620), GREEN, -1
    )

    draw_text(
        frame, "GUARDEX AI | TECHNICAL ASSIGNMENT",
        100, 130, 0.8, BLUE, 2
    )

    draw_text(
        frame, "Guardex EdgeVision",
        100, 240, 2.1, WHITE, 3
    )

    draw_text(
        frame, "Lightweight Conveyor Intelligence",
        100, 310, 1.05, MUTED, 2
    )

    draw_text(
        frame, "01   Cumulative object counting",
        100, 400, 0.9
    )

    draw_text(
        frame, "02   Individual object speed estimation",
        100, 450, 0.9
    )

    draw_text(
        frame, "03   Independent conveyor belt speed",
        100, 500, 0.9
    )

    draw_text(
        frame, "CPU-based | OpenCV | Classical Computer Vision",
        100, 580, 0.75, GREEN
    )

    draw_text(
        frame, "Abhinav | Synthetic conveyor validation",
        100, 650, 0.65, MUTED
    )

    write_static(writer, frame, 5)


def scenario_title(writer, title, description):

    frame = blank_frame()

    cv2.rectangle(
        frame, (70, 220), (80, 450), GREEN, -1
    )

    draw_text(
        frame, title,
        110, 310, 1.45, WHITE, 2
    )

    draw_text(
        frame, description,
        110, 375, 0.85, MUTED
    )

    draw_text(
        frame, "GUARDEX EDGEVISION | TASK 1",
        110, 430, 0.65, BLUE
    )

    write_static(writer, frame, 2)


def append_video(writer, scenario):

    path = INPUT_DIR / f"{scenario}_annotated.mp4"

    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        cap.release()
        raise RuntimeError(f"Invalid FPS: {path}")

    source_index = 0
    output_index = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        if frame.shape[:2] != (HEIGHT, WIDTH):

            frame = cv2.resize(
                frame,
                (WIDTH, HEIGHT),
                interpolation=cv2.INTER_AREA
            )

        source_index += 1

        target_count = round(
            source_index * FPS / source_fps
        )

        while output_index < target_count:
            writer.write(frame)
            output_index += 1

    cap.release()

    if output_index == 0:
        raise RuntimeError(f"No frames decoded: {path}")

    print(
        f"Added {scenario}: "
        f"{output_index / FPS:.2f} seconds"
    )


def final_results(writer):

    frame = blank_frame()

    draw_text(
        frame, "ENGINEERING VALIDATION",
        65, 85, 1.45, WHITE, 2
    )

    draw_text(
        frame, "8 synthetic scenarios | 3,600 frames",
        65, 140, 0.85, MUTED
    )

    metrics = [
        ("Object count", "51 / 51"),
        ("Core processing", "47.56 FPS"),
        ("Video export throughput", "22.50 FPS"),
        ("Belt speed MAE", "0.0060 m/s"),
        ("Object speed MAE", "0.0150 m/s"),
        ("Belt estimate coverage", "99.78%"),
        ("Object estimate coverage", "80.35%"),
    ]

    for index, (label, value) in enumerate(metrics):

        y = 205 + index * 53

        draw_text(
            frame, label,
            70, y, 0.85, WHITE
        )

        draw_text(
            frame, value,
            850, y, 0.9, GREEN, 2
        )

        cv2.line(
            frame,
            (65, y + 15),
            (1210, y + 15),
            (75, 65, 55), 1
        )

    draw_text(
        frame,
        "Synthetic development benchmarks on a local CPU.",
        65, 615, 0.65, MUTED
    )

    draw_text(
        frame,
        "Physical factory and dedicated edge hardware validation pending.",
        65, 650, 0.65, MUTED
    )

    draw_text(
        frame,
        "github.com/abhinav2719/Guardex-EdgeVision",
        65, 690, 0.65, BLUE
    )

    write_static(writer, frame, 6)


def main():

    for scenario, _, _ in SCENARIOS:

        path = INPUT_DIR / f"{scenario}_annotated.mp4"

        if not path.is_file():
            raise FileNotFoundError(path)

    writer = cv2.VideoWriter(
        str(OUTPUT_FILE),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT)
    )

    if not writer.isOpened():
        raise RuntimeError("Cannot initialize video writer")

    try:

        introduction(writer)

        for scenario, title, description in SCENARIOS:

            scenario_title(
                writer, title, description
            )

            append_video(writer, scenario)

        final_results(writer)

    finally:
        writer.release()

    cap = cv2.VideoCapture(str(OUTPUT_FILE))

    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    cap.release()

    if frames <= 0 or fps <= 0:
        raise RuntimeError("Output verification failed")

    size_mb = OUTPUT_FILE.stat().st_size / (1024 ** 2)

    print("\nDEMONSTRATION VIDEO GENERATED")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Resolution: {WIDTH} x {HEIGHT}")
    print(f"Frames: {frames}")
    print(f"Duration: {frames / fps:.2f} seconds")
    print(f"File size: {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
