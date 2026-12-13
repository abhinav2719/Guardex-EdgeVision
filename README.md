# Guardex EdgeVision

### Lightweight Computer Vision for Industrial Operational Intelligence

A CPU-oriented computer vision system for conveyor monitoring and classical reference-based instance recognition, developed for the Guardex AI Computer Vision & AI Assignment.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?logo=scipy&logoColor=white)
![Inference](https://img.shields.io/badge/Inference-CPU-green)
![Approach](https://img.shields.io/badge/Approach-Classical%20CV-orange)

---

## Overview

Industrial environments require reliable operational monitoring under challenging conditions, including touching objects, irregular spacing, changing conveyor speeds and inconsistent illumination.

Guardex EdgeVision addresses these challenges through two independent, lightweight computer vision pipelines without requiring pretrained object detection models or cloud inference services.

| Task | Objective |
|---|---|
| Task 1 — Conveyor Intelligence | Object counting, individual object speed and independent belt speed estimation |
| Task 2 — Instance Recognition | Classical detection and reference-based classification of physical objects |

## System Architecture

```mermaid
flowchart TD
    A["Guardex EdgeVision"] --> B["Task 1: Conveyor Intelligence"]
    A --> C["Task 2: Instance Recognition"]

    B --> D["Synthetic CCTV Footage"]
    D --> E["Calibration and Preprocessing"]
    E --> F["Detection and Tracking"]
    E --> G["Independent Belt Optical Flow"]
    F --> H["Counting and Object Speed"]
    G --> I["Belt Speed Estimation"]
    H --> J["Operational Intelligence"]
    I --> J
    J --> K["Annotated Video and Metrics"]

    C --> L["Physical Object Photograph"]
    L --> M["Preprocessing and Segmentation"]
    M --> N["Instance Detection"]
    N --> O["Handcrafted Features"]
    P["Reference Feature Database"] --> Q["Similarity Matching"]
    O --> Q
    Q --> R["Annotated Image and Predictions"]

    K --> S["Engineering Validation"]
    R --> S
    S --> T["Benchmark Reports and Automated Tests"]

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef process fill:#F1F5F9,stroke:#64748B,color:#0F172A
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef core fill:#312E81,stroke:#4338CA,color:#FFFFFF

    class A,B,C core
    class D,L,P input
    class E,F,G,H,I,J,M,N,O,Q,S process
    class K,R,T output
```


## Performance Highlights

| Metric | Result |
|---|---:|
| Conveyor scenarios evaluated | 8 |
| Video frames evaluated | 3,600 |
| Objects counted | 51/51 |
| Absolute counting error | 0 |
| Average core processing throughput | 47.56 FPS |
| Belt speed MAE | 0.006005 m/s |
| Object speed MAE | 0.014981 m/s |
| Belt speed estimation coverage | 99.78% |
| Object speed estimation coverage | 80.35% |
| Physical instances recognized | 10/10 |
| Non-reference instances classified correctly | 8/8 |

Task 1 results were obtained using synthetic conveyor footage. Task 2 results were obtained using a single physical photograph used during development. Performance on dedicated industrial edge hardware remains unverified.

---

## Task 1 — Conveyor Intelligence
### Conveyor Monitoring Demonstration

![Conveyor Monitoring](assets/showcase/conveyor_monitoring.jpg)



*Annotated synthetic CCTV footage showing object tracking, cumulative counting, individual object speeds and independent conveyor belt speed.*

### Demonstration Videos

| Scenario | Annotated Demonstration |
|---|---|
| Normal operation | [View video](assets/output/normal_annotated.mp4) |
| Touching objects | [View video](assets/output/touching_annotated.mp4) |
| Uneven spacing | [View video](assets/output/uneven_spacing_annotated.mp4) |
| Variable speed | [View video](assets/output/variable_speed_annotated.mp4) |
| Stop-start operation | [View video](assets/output/stop_start_annotated.mp4) |
| Empty conveyor | [View video](assets/output/empty_belt_annotated.mp4) |
| Changing illumination | [View video](assets/output/lighting_annotated.mp4) |
| Object slip | [View video](assets/output/object_slip_annotated.mp4) |


### Features

- Real-time-oriented object detection and tracking.
- Direction-aware cumulative object counting.
- Individual object speed estimation in metres per second.
- Independent conveyor belt speed estimation.
- Conveyor stopping and restarting detection.
- Object slip detection.
- Handling of touching objects and uneven spacing.
- Perspective-aware metric calibration.
- Annotated video generation.

### Conveyor Processing Workflow

```mermaid
flowchart TD
    A["CCTV Video Frame"] --> B["ROI and Perspective Calibration"]
    B --> C["Foreground Segmentation"]
    C --> D["Morphology and Watershed"]
    D --> E["Object Detection"]
    E --> F["Kalman and Hungarian Tracking"]

    F --> G["Line Crossing Counter"]
    F --> H["Metric Displacement"]
    H --> I["Individual Object Speed"]

    B --> J["Belt Region Mask"]
    E --> J
    J --> K["Sparse Optical Flow"]
    K --> L["Independent Belt Speed"]

    I --> M["Slip Detection"]
    L --> M
    L --> N["Motion State Estimation"]

    G --> O["Live Visualization"]
    I --> O
    L --> O
    M --> O
    N --> O

    O --> P["Annotated Video"]

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef analysis fill:#FEF3C7,stroke:#D97706,color:#78350F

    class A input
    class G,I,L,M,N analysis
    class O,P output
```


### Technical Approach

The system uses classical image processing and lightweight motion estimation rather than deep learning-based object detection.

| Component | Technique |
|---|---|
| Camera calibration | Homography and perspective transformation |
| Foreground detection | HSV/LAB segmentation |
| Object separation | Contour processing and watershed |
| Tracking | Kalman filtering and Hungarian assignment |
| Counting | Direction-aware line crossing with hysteresis |
| Object speed | Calibrated displacement over time |
| Belt speed | Sparse optical flow |
| Motion-state detection | Filtered speed estimates |
| Slip detection | Comparison of object and belt velocities |

Belt speed is estimated independently of object motion, allowing the system to measure conveyor speed even when no objects are present.

### Evaluation Scenarios

| Scenario | Actual | Predicted | Processing FPS |
|---|---:|---:|---:|
| Normal | 8 | 8 | 49.04 |
| Touching objects | 10 | 10 | 43.22 |
| Uneven spacing | 6 | 6 | 45.96 |
| Variable speed | 8 | 8 | 47.58 |
| Stop-start | 6 | 6 | 50.68 |
| Empty belt | 0 | 0 | 49.19 |
| Changing illumination | 8 | 8 | 44.11 |
| Object slip | 5 | 5 | 52.19 |

All eight scenarios achieved exact final counts.

### Challenging Operating Conditions

![Conveyor Edge Cases](assets/showcase/conveyor_edge_cases.jpg)

*Visual demonstrations covering touching objects, variable speeds, changing illumination, empty conveyors, stop-start operation and object slipping.*

### Computational Performance

![Processing Throughput](assets/showcase/processing_fps.jpg)

All eight simulated scenarios exceed the 30 FPS input rate in average core processing throughput.

### Speed Estimation Accuracy

![Speed Accuracy](assets/showcase/speed_accuracy.jpg)

Speed estimation errors are calculated over valid estimates. Belt and object speed coverage are reported separately in the engineering validation report.



### Operational Intelligence

- Slip detection precision: 100%.
- Slip detection recall: 79.43%.
- Stop-state detection recall: 94.64%.
- Stop detection delay: 200 ms.
- Restart detection delay: 100 ms.
- Motion transitions detected: 2/2.

### Synthetic Conveyor Simulator

A deterministic OpenCV and NumPy-based simulator generates conveyor footage with configurable object movement, perspective, belt texture, illumination changes, irregular spacing and motion conditions.

Ground-truth annotations are stored separately and used for evaluation rather than inference.

The simulator provides a reproducible development environment but is not a replacement for real-factory validation.

---

## Task 2 — Classical Instance Recognition

### Objective

Detect and classify individual physical objects using reference regions and classical computer vision without YOLO, pretrained detectors, segmentation foundation models or vision-language models.

### Physical Evaluation Setup

The evaluated photograph contains:

- Five black pens.
- Five blue pens.
- One registered reference instance per category.

The remaining eight instances are classified through handcrafted feature matching.

### Instance Recognition Workflow

```mermaid
flowchart TD
    A["Input Photograph"] --> B["Resize and Illumination Normalization"]
    B --> C["LAB and HSV Analysis"]
    C --> D["Foreground Segmentation"]
    D --> E["Morphological Processing"]
    E --> F["Contour Detection"]
    F --> G["Geometric Filtering"]
    G --> H["Individual Instance Regions"]

    H --> I["Color Features"]
    H --> J["Shape Features"]
    H --> K["Texture Features"]

    I --> L["Weighted Similarity Matching"]
    J --> L
    K --> L

    M["Registered Reference Regions"] --> N["Cached Reference Features"]
    N --> L

    L --> O{"Similarity Threshold Met?"}

    O -->|Yes| P["Assign Reference Category"]
    O -->|No| Q["Unknown Category"]

    P --> R["Annotated Image"]
    Q --> R
    R --> S["JSON Predictions and Metrics"]

    classDef input fill:#DBEAFE,stroke:#2563EB,color:#172554
    classDef feature fill:#EDE9FE,stroke:#7C3AED,color:#4C1D95
    classDef output fill:#DCFCE7,stroke:#16A34A,color:#14532D
    classDef unknown fill:#FEF3C7,stroke:#D97706,color:#78350F

    class A,M input
    class I,J,K,N,L feature
    class P,R,S output
    class Q unknown
```


### Recognition Pipeline

1. Image loading and resolution normalization.
2. Illumination normalization.
3. LAB and HSV foreground segmentation.
4. Morphological noise removal.
5. Contour-based instance detection.
6. Geometric filtering.
7. Color, shape and texture feature extraction.
8. Weighted reference similarity matching.
9. Category assignment or unknown rejection.
10. Annotated instance visualization.

### Recognition Results

| Metric | Result |
|---|---:|
| Total physical objects | 10 |
| Detected instances | 10 |
| Black pens correctly classified | 5/5 |
| Blue pens correctly classified | 5/5 |
| Detection precision | 100% |
| Detection recall | 100% |
| Classification accuracy | 100% |
| Non-reference classification accuracy | 100% (8/8) |

### Recognition Output

![Recognition Comparison](assets/showcase/recognition_comparison.jpg)

*Original physical photograph compared with the classical computer vision recognition output. All ten instances were correctly detected and classified in this development image.*


The reported recognition accuracy applies to the evaluated photograph and does not establish independent test-set generalization.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application implementation |
| OpenCV | Image processing and computer vision |
| NumPy | Numerical operations |
| SciPy | Optimization and assignment |
| Pytest | Automated testing |
| Git | Version control |

No pretrained model weights, GPU inference framework or external AI inference API is required.

---

## Project Structure

```text
Guardex-EdgeVision/
├── simulator/
├── task1_conveyor/
├── task2_recognition/
├── assets/
│   ├── input/
│   ├── output/
│   ├── references/
│   └── ground_truth/
├── benchmarks/
├── tests/
├── docs/
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
└── README.md
```

## Installation

Python 3.11 or newer is recommended, subject to dependency compatibility.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running Task 1

Run conveyor processing on the normal scenario:

```bash
python -m task1_conveyor.main --input assets/input/normal.mp4 --calibration assets/ground_truth/calibration.json --output assets/output/normal_annotated.mp4
```

Replace the input filename to evaluate other conveyor scenarios.

The generated video displays object tracking, cumulative count, individual object speeds, belt speed and operating status.

## Running Task 2

```bash
python -m task2_recognition.main --input assets/input/pens_normal.jpg
```

Generated outputs include:

- Annotated recognition photograph.
- Foreground segmentation mask.
- Structured JSON predictions.
- Category counts.
- Processing latency measurements.

## Automated Testing

```bash
python -m pytest tests -v
```

## Recognition Benchmark

```bash
python benchmarks/evaluate_recognition.py --input assets/input/pens_normal.jpg --runs 20
```

## Resource Profiling

On Windows:

```bash
python benchmarks/resource_profile.py
```

## Benchmark Reports

| Report | Description |
|---|---|
| [Task 1 summary](benchmarks/task1_summary.json) | Consolidated conveyor metrics |
| [Counting results](benchmarks/counting_results.csv) | Scenario-wise counting performance |
| [Speed results](benchmarks/speed_results.csv) | Speed estimation evaluation |
| [Recognition results](benchmarks/recognition_results.csv) | Instance recognition evaluation |
| [Recognition summary](benchmarks/recognition_summary.txt) | Recognition accuracy and latency |
| [Resource profile](benchmarks/resource_profile.json) | Development-computer resource measurements |
| [Test summary](benchmarks/test_summary.txt) | Automated test results |
| [Environment report](benchmarks/environment_report.txt) | Development environment details |

## Documentation

- [Synthetic conveyor simulation](docs/simulation.md)
- [Object detection and tracking](docs/task1_detection_tracking.md)
- [Speed estimation](docs/task1_speed_estimation.md)
- [Classical instance recognition](docs/task2_recognition.md)
- [Resource optimization review](docs/optimization_review.md)
- [Final engineering validation report](docs/engineering_validation_report.md)

---

## Edge-Oriented Design

The system prioritizes computational efficiency through:

- Classical computer vision operations.
- Sparse optical flow instead of dense motion estimation.
- Lightweight object tracking.
- Region-of-interest processing.
- Bounded recognition image resolution.
- Cached reference feature descriptors.
- Offline CPU-based inference.

Core conveyor processing achieved 47.56 FPS on the development computer. Annotated video export achieved 22.50 FPS, identifying video encoding as a separate optimization opportunity.

## Known Limitations

- Conveyor evaluation uses synthetic footage.
- Actual factory CCTV conditions remain untested.
- Object speed estimation is unavailable for some observations.
- Slip detection has incomplete recall.
- Video export throughput is below 30 FPS.
- Instance recognition was evaluated on one development photograph.
- Dedicated industrial edge-device performance remains unverified.

## Future Scope

- Real-factory CCTV validation.
- Deployment benchmarking on representative edge hardware.
- Asynchronous video capture and encoding.
- Improved tracking during prolonged occlusion.
- Adaptive illumination and segmentation techniques.
- Independent recognition datasets with additional categories.
- Sustained runtime and thermal-performance evaluation.

## Author

**Abhinav**

Developed as part of the Guardex AI Computer Vision & AI Assignment.

---

*Designed around measurable performance, computational efficiency and practical computer vision engineering.*