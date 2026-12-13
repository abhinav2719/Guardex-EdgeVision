from pathlib import Path

import cv2
import numpy as np
import pytest

from task2_recognition.preprocessing import (
    load_image,
    preprocess_image
)

from task2_recognition.segmentation import (
    segment_foreground
)

from task2_recognition.detection import (
    detect_instances
)

from task2_recognition.features import (
    extract_reference_features
)

from task2_recognition.matcher import (
    histogram_similarity,
    compare_features,
    classify_instance
)

from task2_recognition.pipeline import (
    RecognitionPipeline
)

from task2_recognition.visualization import (
    create_annotated_image
)


IMAGE_PATH = Path(
    "assets/input/pens_normal.jpg"
)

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


@pytest.fixture(scope="module")
def pipeline():
    return RecognitionPipeline()


@pytest.fixture(scope="module")
def results(pipeline):
    return pipeline.process(IMAGE_PATH)


def test_input_image_exists():
    assert IMAGE_PATH.is_file()


def test_image_loading():
    image = load_image(IMAGE_PATH)

    assert image is not None
    assert image.ndim == 3
    assert image.shape[2] == 3


def test_preprocessing():

    image = load_image(IMAGE_PATH)
    result = preprocess_image(image)

    assert "resized" in result
    assert "hsv" in result
    assert "lab" in result
    assert "gray" in result

    assert max(
        result["resized"].shape[:2]
    ) <= 1600


def test_foreground_segmentation():

    image = load_image(IMAGE_PATH)

    preprocessed = preprocess_image(image)

    result = segment_foreground(preprocessed)

    mask = result["final_mask"]

    assert mask.dtype == np.uint8
    assert mask.ndim == 2

    assert set(
        np.unique(mask)
    ).issubset({0, 255})

    assert np.count_nonzero(mask) > 0


def test_empty_mask():

    mask = np.zeros(
        (720, 1280),
        dtype=np.uint8
    )

    instances = detect_instances(mask)

    assert len(instances) == 0


def test_reference_loading():

    references = extract_reference_features()

    categories = {
        reference["category"]
        for reference in references
    }

    assert "Black Pen" in categories
    assert "Blue Pen" in categories

    assert len(references) >= 2


def test_identical_histograms():

    hist = np.array(
        [0.1, 0.2, 0.3, 0.4],
        dtype=np.float32
    )

    score = histogram_similarity(
        hist, hist
    )

    assert score == pytest.approx(
        1.0, abs=1e-6
    )


def test_different_histograms():

    hist1 = np.array(
        [1, 0, 0],
        dtype=np.float32
    )

    hist2 = np.array(
        [0, 0, 1],
        dtype=np.float32
    )

    score = histogram_similarity(
        hist1, hist2
    )

    assert score == pytest.approx(
        0.0, abs=1e-6
    )


def test_reference_self_similarity():

    references = extract_reference_features()

    features = references[0]["features"]

    result = compare_features(
        features, features
    )

    assert result["similarity"] == pytest.approx(
        1.0, abs=1e-5
    )


def test_missing_references():

    with pytest.raises(ValueError):

        classify_instance({}, [])


def test_total_instance_count(results):

    assert results["total_instances"] == 10


def test_category_counts(results):

    assert results["category_counts"].get(
        "Black Pen", 0
    ) == 5

    assert results["category_counts"].get(
        "Blue Pen", 0
    ) == 5

    assert results["category_counts"].get(
        "Unknown", 0
    ) == 0


def test_instance_classification(results):

    predictions = {
        item["instance_id"]: item["label"]
        for item in results["predictions"]
    }

    assert predictions == GROUND_TRUTH


def test_non_reference_classification(results):

    reference_ids = {2, 4}

    for prediction in results["predictions"]:

        instance_id = prediction["instance_id"]

        if instance_id not in reference_ids:

            assert prediction["label"] == (
                GROUND_TRUTH[instance_id]
            )


def test_similarity_score_range(results):

    for prediction in results["predictions"]:

        assert 0 <= prediction["similarity"] <= 1

        assert 0 <= prediction[
            "similarity_margin"
        ] <= 1


def test_unique_instance_ids(results):

    ids = [
        item["instance_id"]
        for item in results["predictions"]
    ]

    assert len(ids) == len(set(ids))


def test_processing_timings(results):

    for latency in results["timings"].values():

        assert np.isfinite(latency)
        assert latency >= 0

    assert results["timings"][
        "total_processing_ms"
    ] > 0


def test_annotated_image(results):

    annotated = create_annotated_image(results)

    assert annotated is not None
    assert annotated.dtype == np.uint8
    assert annotated.ndim == 3

    assert annotated.shape[0] > (
        results["image"].shape[0]
    )


def test_repeatability(pipeline, results):

    second_result = pipeline.process(
        IMAGE_PATH
    )

    first_predictions = [
        (item["instance_id"], item["label"])
        for item in results["predictions"]
    ]

    second_predictions = [
        (item["instance_id"], item["label"])
        for item in second_result["predictions"]
    ]

    assert first_predictions == second_predictions


def test_blank_image(pipeline, tmp_path):

    blank = np.full(
        (720, 1280, 3),
        255,
        dtype=np.uint8
    )

    path = tmp_path / "blank.jpg"

    assert cv2.imwrite(str(path), blank)

    result = pipeline.process(path)

    assert result["total_instances"] == 0
    assert result["predictions"] == []