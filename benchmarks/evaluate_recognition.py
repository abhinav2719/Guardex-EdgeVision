import argparse
import csv
import platform
import statistics
import sys

from pathlib import Path

import cv2

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from task2_recognition.pipeline import RecognitionPipeline


# Manually verified ground truth.
# Used exclusively for evaluation, never inference.
GROUND_TRUTH = {
    1: "Blue Pen",
    2: "Black Pen",
    3: "Black Pen",
    4: "Blue Pen",
    5: "Black Pen",
    6: "Blue Pen",
    7: "Black Pen",
    8: "Blue Pen",
    9: "Blue Pen",
    10: "Black Pen"
}

REFERENCE_IDS = {2, 4}


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="assets/input/pens_normal.jpg"
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=20
    )

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be positive")

    pipeline = RecognitionPipeline()

    # Warm-up
    for _ in range(3):
        pipeline.process(args.input)

    records = []

    for run in range(1, args.runs + 1):

        result = pipeline.process(args.input)

        records.append({
            "run": run,
            **result["timings"],
            "total_instances": result["total_instances"]
        })

        print(
            f"Run {run:02d}: "
            f"{result['timings']['total_processing_ms']:.2f} ms"
        )

    latencies = [
        record["total_processing_ms"]
        for record in records
    ]

    predictions = result["predictions"]

    predicted_labels = {
        item["instance_id"]: item["label"]
        for item in predictions
    }

    correct = sum(
        predicted_labels.get(i) == label
        for i, label in GROUND_TRUTH.items()
    )

    non_reference_ids = (
        set(GROUND_TRUTH) - REFERENCE_IDS
    )

    non_reference_correct = sum(
        predicted_labels.get(i) == GROUND_TRUTH[i]
        for i in non_reference_ids
    )

    accuracy = (
        correct / len(GROUND_TRUTH) * 100
    )

    non_reference_accuracy = (
        non_reference_correct
        / len(non_reference_ids)
        * 100
    )

    average = statistics.mean(latencies)

    output_dir = Path("benchmarks")
    output_dir.mkdir(exist_ok=True)

    csv_path = (
        output_dir / "recognition_results.csv"
    )

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)

    summary = f"""
GUARDEX EDGEVISION - TASK 2 BENCHMARK
====================================
Platform: {platform.platform()}
Processor: {platform.processor()}
OpenCV: {cv2.__version__}
Measured runs: {args.runs}
Warm-up runs: 3

RECOGNITION RESULTS
-------------------
Detected objects: {result['total_instances']}
Correct instance labels: {correct}/10
Classification accuracy: {accuracy:.2f}%
Non-reference accuracy: {non_reference_accuracy:.2f}%

PERFORMANCE
-----------
Average latency: {average:.2f} ms
Median latency: {statistics.median(latencies):.2f} ms
Minimum latency: {min(latencies):.2f} ms
Maximum latency: {max(latencies):.2f} ms
Standard deviation: {statistics.pstdev(latencies):.2f} ms
Reference loading: {pipeline.reference_loading_ms:.2f} ms

LIMITATIONS
-----------
Measured on the development computer.
No physical edge-device benchmark performed.
Repeated runs use the same photograph.
Instance IDs must match the verified detection image.
References originate from the evaluation photograph.
Latency includes image loading and recognition,
but excludes visualization and output writing.
"""

    summary_path = (
        output_dir / "recognition_summary.txt"
    )

    summary_path.write_text(
        summary,
        encoding="utf-8"
    )

    print(summary)
    print(f"CSV saved: {csv_path}")
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    main()