# Task 2 — Classical Reference-Based Instance Recognition

## 1. Objective

Develop a lightweight computer vision system capable of identifying, localizing and classifying individual objects within a photograph using classical computer vision techniques, without pretrained object detectors or neural networks.

Five black pens and five blue pens were selected as alternative physical objects for the recognition task.

## 2. Technology Stack

- Python
- OpenCV
- NumPy
- Pytest

The recognition pipeline is CPU-based and does not require model training, GPU acceleration, cloud inference or external AI APIs.

## 3. System Architecture

Input Photograph → Image Preprocessing → Foreground Segmentation → Contour Detection → Geometric Filtering → Feature Extraction → Reference Matching → Classification → Annotated Output

## 4. Technical Approach

### Image Preprocessing

The input photograph is resized while maintaining its aspect ratio. Gaussian filtering reduces image noise, while illumination normalization and HSV and LAB color representations support foreground analysis.

### Foreground Segmentation

Background color is estimated using pixels near the image boundaries. LAB color distance, brightness and saturation information are combined to distinguish foreground objects from the background.

Morphological closing and opening improve mask continuity and remove small unwanted regions.

### Instance Detection

External contours are extracted from the foreground mask. Candidate objects are filtered using area, aspect ratio, length, thickness, solidity and boundary conditions.

Minimum-area rotated bounding boxes are used to localize elongated objects regardless of their orientation.

### Reference Registration

One black pen and one blue pen are registered as reference instances. Their cropped images and segmentation masks are stored locally.

The system extracts reference features automatically during initialization.

### Feature Extraction

Three complementary feature groups are extracted:

| Feature group | Descriptors | Weight |
|---|---|---:|
| Color | HSV histograms, LAB statistics | 70% |
| Shape | Aspect ratio, solidity, extent, circularity, Hu moments | 20% |
| Texture | Intensity and gradient statistics | 10% |

Color receives the highest weight because both object categories have similar geometric characteristics but different appearances.

### Reference Matching

Each detected instance is compared against the registered reference features.

Histogram similarity, geometric similarity and texture distance are combined into a weighted similarity score.

The category with the highest similarity is selected. Instances below the configured similarity threshold are classified as Unknown.

Similarity scores are heuristic matching scores rather than calibrated probabilities.

## 5. Observed Recognition Results

The manually verified development photograph contains ten physical objects.

| Metric | Observed result |
|---|---:|
| Ground-truth objects | 10 |
| Detected objects | 10 |
| Black pens classified | 5 |
| Blue pens classified | 5 |
| False-positive detections | 0 |
| Missed detections | 0 |
| Detection precision | 100% |
| Detection recall | 100% |
| Overall classification accuracy | 100% |
| Non-reference instance accuracy | 100% |

Two objects were registered as references. The remaining eight instances were correctly classified.

These results apply only to the development photograph and do not establish independent-image generalization.

## 6. Edge Deployment Considerations

The system uses lightweight image-processing operations instead of computationally expensive neural-network inference.

Key design decisions include:

- Bounded input image resolution.
- CPU-based feature extraction.
- Reference feature caching during initialization.
- Compact handcrafted feature representations.
- No pretrained model weights.
- No network dependency during recognition.

Actual edge-device performance requires additional hardware-specific benchmarking.

## 7. Execution Instructions

From the project root:

```bash
python -m task2_recognition.main --input assets/input/pens_normal.jpg
```

Performance benchmarking:

```bash
python benchmarks/evaluate_recognition.py --input assets/input/pens_normal.jpg --runs 20
```

Automated testing:

```bash
python -m pytest tests/test_recognition.py -v
```

## 8. Generated Outputs

- Annotated recognition photograph
- Foreground segmentation mask
- Structured JSON recognition report
- Processing latency benchmark CSV
- Benchmark summary
- Automated test reports

## 9. Limitations

- Evaluation currently uses a single development photograph.
- Reference instances originate from the same photograph.
- Segmentation parameters were tuned using the development image.
- Significant object overlap may merge neighboring contours.
- Complex backgrounds and extreme illumination changes require further validation.
- Performance has not been verified on dedicated industrial edge hardware.

## 10. Future Improvements

- Adaptive foreground segmentation.
- Separation of touching and overlapping instances.
- Multiple reference examples per category.
- Independent-image validation under different lighting conditions.
- Hardware-specific performance optimization.
- Automated calibration of similarity thresholds.

## 11. Conclusion

The project demonstrates a classical computer vision approach to instance recognition without pretrained detectors. It combines foreground segmentation, geometric localization and handcrafted feature matching to identify individual objects using a lightweight CPU-based architecture.