from collections import Counter
from time import perf_counter

from .preprocessing import (
    load_image,
    preprocess_image
)

from .segmentation import segment_foreground
from .detection import detect_instances

from .features import (
    extract_features,
    extract_reference_features
)

from .matcher import classify_instance


class RecognitionPipeline:

    def __init__(self):

        start = perf_counter()

        self.references = extract_reference_features()

        self.reference_loading_ms = (
            perf_counter() - start
        ) * 1000

    def process(self, image_path):

        total_start = perf_counter()

        timings = {}

        # Stage 1: Image loading
        start = perf_counter()

        image = load_image(image_path)

        timings["image_loading_ms"] = (
            perf_counter() - start
        ) * 1000

        # Stage 2: Preprocessing
        start = perf_counter()

        preprocessed = preprocess_image(image)

        timings["preprocessing_ms"] = (
            perf_counter() - start
        ) * 1000

        # Stage 3: Foreground segmentation
        start = perf_counter()

        segmentation = segment_foreground(
            preprocessed
        )

        timings["segmentation_ms"] = (
            perf_counter() - start
        ) * 1000

        # Stage 4: Instance detection
        start = perf_counter()

        instances = detect_instances(
            segmentation["final_mask"]
        )

        timings["detection_ms"] = (
            perf_counter() - start
        ) * 1000

        # Stage 5: Feature extraction and matching
        start = perf_counter()

        predictions = []

        for instance in instances:

            x, y, w, h = instance["bounding_box"]

            crop = preprocessed["resized"][
                y:y+h, x:x+w
            ]

            mask = instance["mask"][
                y:y+h, x:x+w
            ]

            features = extract_features(
                crop, mask
            )

            classification = classify_instance(
                features,
                self.references
            )

            predictions.append({
                "instance_id": instance["id"],
                "bounding_box": [x, y, w, h],
                "rotated_box": (
                    instance["rotated_box"].tolist()
                ),
                "center": list(instance["center"]),
                "area": instance["area"],
                "aspect_ratio": (
                    instance["aspect_ratio"]
                ),
                **classification
            })

        timings["recognition_ms"] = (
            perf_counter() - start
        ) * 1000

        counts = Counter(
            item["label"]
            for item in predictions
        )

        timings["total_processing_ms"] = (
            perf_counter() - total_start
        ) * 1000

        return {
            "image_path": str(image_path),
            "image": preprocessed["resized"],
            "foreground_mask": (
                segmentation["final_mask"]
            ),
            "image_scale": preprocessed["scale"],
            "total_instances": len(predictions),
            "category_counts": dict(counts),
            "predictions": predictions,
            "timings": timings,
            "reference_loading_ms": (
                self.reference_loading_ms
            )
        }