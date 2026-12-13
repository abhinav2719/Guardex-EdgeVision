# Phase 2 conveyor simulator

All footage is synthetic. It does not depict a real factory. The simulator produces repeatable input for offline evaluation. It does no detection or tracking.

## Run on Windows

From the project root in PowerShell, use the environment with the dependencies in requirements.txt.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python -m simulator.generate --scenario all --duration 15 --fps 30 --width 1280 --height 720 --seed 42
python -m simulator.generate --scenario lighting --duration 5 --lighting 0.35 --width 640 --height 360 --output-dir assets/demo/input --ground-truth-dir assets/demo/ground_truth
```

Each run replaces the selected scenario files and shared calibration. Use a separate directory pair for each resolution or frame rate. Paths resolve from the project root and must stay inside it. Choose even dimensions of at least 64 pixels and a positive integer FPS. Duration is in seconds. The simulator rounds duration times FPS to the nearest frame and writes frames incrementally with OpenCV mp4v. It reopens each video and checks the frame rate, decoded dimensions and exact frame count before writing the summary. A failed run may leave partial outputs.

## Camera and motion

The belt plane is 4.0 m long and 1.2 m wide. Its origin is the far left corner. Positive x runs downstream to the right and positive y runs toward the near rail. Pixel coordinates start at the upper left. To project a point, multiply the column vector (x, y, 1) by the world_to_pixel matrix in assets/ground_truth/calibration.json and divide the first two components by the third. Invert the matrix to recover belt-plane coordinates. Apply this to contact points on the belt. Raised box tops have an approximate vertical offset.

The six yellow crosses in assets/input/calibration.png mark all combinations of x = 0.55, 2.00, 3.45 m and y = 0.08, 1.12 m. The JSON lists their subpixel projections, belt dimensions, resolution, FPS and counting line. The middle pair lies on x = 2 m. Markers appear only in the calibration image.

Frame i samples time i / FPS. The renderer samples the rubber texture at world x minus accumulated belt travel. Each speed applies over the following frame interval. A box moves its own speed divided by FPS in metres per interval. An event belongs to the first sampled frame where the centre reaches or passes the line from upstream. A partially visible box can have its centre outside the belt.

## Scenarios

| MP4 stem | Behaviour |
| --- | --- |
| normal | 1.05 m centre spacing and 0.55 m/s belt speed |
| touching | Pairs of 0.44 m long boxes with adjacent edges in contact |
| uneven_spacing | Seeded centre spacings from 0.57 to 1.67 m |
| variable_speed | Two sinusoidal cycles per clip, from 0.25 to 0.85 m/s |
| stop_start | Belt and boxes stop from 35% through just before 60% of the clip |
| empty_belt | Moving rubber and rails with no boxes |
| lighting | Five-second sinusoidal exposure cycle with fractional amplitude set by --lighting (0 to 1, default 0.24) |
| object_slip | Leading box travels at 64% of belt speed, with extra initial clearance to prevent collisions |

## Evaluation files

Use only the raw MP4s in assets/input and camera calibration for inference. Keep the following files in assets/ground_truth exclusive to offline evaluation.

- Each scenario.jsonl has one record per frame with frame_index, timestamp_s, belt_speed_mps, belt_distance_m, objects and crossings. The crossings array contains scenario-local object IDs.
- Each object records id, centre x_m and y_m, length_m, width_m, speed_mps, visibility and bbox_xyxy. The box bounds are continuous pixel coordinates (left, top, right, bottom) of the clipped silhouette, excluding shadows. Invisible objects intersecting the belt have null bounds. Visibility is the fraction of projected silhouette area inside the camera and conveyor end boundaries before occlusion by other boxes.
- Each scenario_summary.csv reports frame count, total crossings and minimum, arithmetic mean and maximum speeds in m/s. Belt samples have equal weight per frame. Object samples have equal weight per recorded object per frame, including partial entries. Object statistics are blank for the empty belt.

## Limitations

This is a planar model with stylized cardboard, tape, shadows, repeating rubber texture, mild blur and sensor noise. It omits lens distortion, collision dynamics, realistic auto-exposure and physical 3D lighting. Stops change speed instantaneously. Very low frame rates can skip visible motion between samples. Reuse the seed and software environment for repeatable frames. Encoded bytes may differ across codec builds. Synthetic results alone cannot establish real-world accuracy.
