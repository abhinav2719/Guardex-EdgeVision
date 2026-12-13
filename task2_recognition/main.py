import argparse
import json
from pathlib import Path

import cv2

from .pipeline import RecognitionPipeline
from .features import make_serializable
from .visualization import create_annotated_image


def main():

    parser = argparse.ArgumentParser(
        description="Guardex EdgeVision - Classical Object Recognition"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input photograph"
    )

    parser.add_argument(
        "--output-dir",
        default="assets/output/task2",
        help="Output directory"
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize recognition pipeline
    pipeline = RecognitionPipeline()

    # Process input photograph
    results = pipeline.process(args.input)

    # Generate annotated photograph
    annotated = create_annotated_image(results)

    annotated_path = output_dir / "pens_annotated.jpg"

    if not cv2.imwrite(
        str(annotated_path),
        annotated,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    ):
        raise IOError("Failed to save annotated image.")

    # Save foreground mask
    mask_path = output_dir / "foreground_mask.png"

    if not cv2.imwrite(
        str(mask_path),
        results["foreground_mask"]
    ):
        raise IOError("Failed to save foreground mask.")

    # Generate JSON report
    report = {
        key: value
        for key, value in results.items()
        if key not in ["image", "foreground_mask"]
    }

    report_path = output_dir / "pens_results.json"

    report_path.write_text(
        json.dumps(
            make_serializable(report),
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    # Display results
    print("=" * 65)
    print("GUARDEX EDGEVISION")
    print("CLASSICAL OBJECT RECOGNITION")
    print("=" * 65)

    for prediction in results["predictions"]:

        print(
            f"ID {prediction['instance_id']:02d} | "
            f"{prediction['label']:12s} | "
            f"Similarity: {prediction['similarity']:.4f}"
        )

    print("\nOBJECT COUNTS")
    print("-" * 65)

    for category, count in sorted(
        results["category_counts"].items()
    ):
        print(f"{category}: {count}")

    print(f"Total: {results['total_instances']}")

    print("\nPROCESSING PERFORMANCE")
    print("-" * 65)

    for stage, latency in results["timings"].items():
        print(f"{stage}: {latency:.2f} ms")

    print(
        f"Reference loading: "
        f"{results['reference_loading_ms']:.2f} ms"
    )

    print("\nGENERATED OUTPUTS")
    print("-" * 65)

    print(f"Annotated image: {annotated_path}")
    print(f"Foreground mask: {mask_path}")
    print(f"JSON report: {report_path}")

    print("=" * 65)


if __name__ == "__main__":
    main()