# Guardex EdgeVision
## Final Engineering Validation Report

### 1. Executive Summary

Guardex EdgeVision is a lightweight, CPU-oriented computer vision system designed to address industrial monitoring and reference-based instance recognition challenges without relying on pretrained object detection models.

The project consists of two independent computer vision pipelines:

- **Task 1:** Conveyor object counting, individual object speed estimation and independent conveyor belt speed estimation.
- **Task 2:** Classical computer vision-based instance detection and reference-based object recognition.

The implementation prioritizes computational efficiency, modularity, reproducibility and transparent performance evaluation.

### 2. Task 1 — Conveyor Intelligence

#### 2.1 Implementation

The conveyor intelligence pipeline combines:

- Perspective calibration and homography transformation.
- Classical foreground segmentation.
- Contour extraction and watershed-based object separation.
- Kalman filtering and Hungarian assignment for tracking.
- Direction-aware line-crossing detection.
- Calibrated object displacement for individual speed estimation.
- Sparse optical flow for independent belt speed estimation.
- Conveyor motion-state monitoring.
- Object slip detection.
- Real-time visual annotations.

Ground-truth annotations are maintained separately from inference and used for performance evaluation.

#### 2.2 Evaluation Methodology

Eight deterministic synthetic conveyor scenarios were generated to represent common industrial operating conditions.

Each scenario contains 450 frames at 30 FPS, resulting in 3,600 evaluated frames and 120 seconds of total footage.

#### 2.3 Counting Performance

| Scenario | Actual Count | Predicted Count | Absolute Error |
|---|---:|---:|---:|
| Normal operation | 8 | 8 | 0 |
| Touching objects | 10 | 10 | 0 |
| Uneven spacing | 6 | 6 | 0 |
| Variable speed | 8 | 8 | 0 |
| Stop-start operation | 6 | 6 | 0 |
| Empty conveyor | 0 | 0 | 0 |
| Changing illumination | 8 | 8 | 0 |
| Object slipping | 5 | 5 | 0 |
| **Total** | **51** | **51** | **0** |

The system achieved exact final counts across all eight simulated scenarios.

#### 2.4 Speed Estimation Performance

| Metric | Measured Result |
|---|---:|
| Belt speed MAE | 0.006005 m/s |
| Belt speed RMSE | 0.017744 m/s |
| Belt speed bias | -0.004196 m/s |
| Belt speed coverage | 99.78% |
| Object speed MAE | 0.014981 m/s |
| Object speed RMSE | 0.030193 m/s |
| Object speed bias | +0.010337 m/s |
| Object speed coverage | 80.35% |

Speed estimation errors are calculated over valid estimates. Coverage is reported separately to account for unavailable measurements.

#### 2.5 Computational Performance

| Scenario | Processing FPS | Mean Latency |
|---|---:|---:|
| Normal | 49.04 | 20.390 ms |
| Touching | 43.22 | 23.139 ms |
| Uneven spacing | 45.96 | 21.757 ms |
| Variable speed | 47.58 | 21.015 ms |
| Stop-start | 50.68 | 19.733 ms |
| Empty belt | 49.19 | 20.330 ms |
| Lighting | 44.11 | 22.669 ms |
| Object slip | 52.19 | 19.160 ms |

Overall processing throughput: **47.56 FPS**

Video export throughput: **22.50 FPS**

Core processing exceeds the 30 FPS input rate in average throughput across every evaluated scenario. Video encoding introduces additional overhead, while occasional processing latency spikes remain an optimization opportunity.

#### 2.6 Operational Intelligence

| Metric | Result |
|---|---:|
| Slip detection precision | 100% |
| Slip detection recall | 79.43% |
| Slip true-positive observations | 139 |
| Slip false-positive observations | 0 |
| Slip false-negative observations | 36 |
| Stop-state detection recall | 94.64% |
| Stop detection delay | 200 ms |
| Restart detection delay | 100 ms |
| Motion transitions detected | 2/2 |
| False stop observations | 3 |

Independent belt speed estimation also remains functional when no objects are present on the conveyor.

### 3. Task 2 — Classical Instance Recognition

#### 3.1 Implementation

The recognition pipeline uses:

- Image preprocessing and illumination normalization.
- LAB and HSV color-space analysis.
- Background estimation and foreground segmentation.
- Morphological noise removal.
- Contour-based instance localization.
- Geometric filtering.
- Reference-region registration.
- Handcrafted color, shape and texture descriptors.
- Weighted similarity-based classification.
- Unknown-category rejection.
- Annotated instance-level visualization.

No pretrained object detector, segmentation foundation model or vision-language model is used.

#### 3.2 Evaluation Setup

A physical photograph containing five black pens and five blue pens was used for evaluation.

One black pen and one blue pen were registered as reference instances. The remaining eight instances were evaluated through reference-based matching.

#### 3.3 Observed Recognition Results

| Metric | Result |
|---|---:|
| Physical objects present | 10 |
| Detected objects | 10 |
| Correctly classified black pens | 5/5 |
| Correctly classified blue pens | 5/5 |
| False-positive detections | 0 |
| Missed detections | 0 |
| Detection precision | 100% |
| Detection recall | 100% |
| Overall classification accuracy | 100% |
| Non-reference classification accuracy | 100% (8/8) |

These results apply to the evaluated photograph. The segmentation parameters and reference regions