# Guardex EdgeVision · Phase 3

All eight recordings are synthetic. These measurements describe a single CPU run on the local Windows machine. They do not demonstrate factory accuracy or guarantee throughput on another device.

## Reproduce

From the project root in PowerShell with the existing virtual environment and Phase 2 assets present, run

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m task1_conveyor.main --input assets/input/normal.mp4 --calibration assets/ground_truth/calibration.json --output assets/output/normal_annotated.mp4
.\.venv\Scripts\python.exe -m benchmarks.evaluate_counting
```

The CLI defaults to headless operation. Use --display for a preview and press Q or Esc to stop. Use --max-frames 120 for a short run. The event file defaults to the output stem followed by .events.jsonl. Every event has a track_id, zero-based frame_index and timestamp_s derived from source FPS. An empty file means no events. Existing output files are overwritten.

Pass --config settings.json to override individual fields from task1_conveyor/config.py. For example, save the following JSON to change the ROI sampling density and counting line.

```json
{"roi_width": 480, "line_m": 1.9, "direction": 1, "band_m": 0.018, "min_hits": 3, "max_missed": 10}
```

```powershell
.\.venv\Scripts\python.exe -m task1_conveyor.main --input assets/input/normal.mp4 --calibration assets/ground_truth/calibration.json --output assets/output/preview.mp4 --headless --max-frames 120 --config settings.json --events-output assets/output/preview.jsonl
```

## Architecture

1. Calibration loads the camera JSON, checks finite geometry, matrix conditioning, belt boundaries and reference point reprojection within one pixel. Videos must match the calibrated resolution. The homography maps belt metres to image pixels. Its inverse and a common horizontal and vertical scale rectify the 4 × 1.2 m belt to 640 × 192 pixels. A static polygon mask excludes areas beyond the belt. The default line comes from calibration at x = 2 m.
2. Detection uses Gaussian smoothing and OpenCV HSV thresholds. Warm saturated cardboard separates from the grey belt and metal. A broad value range tolerates exposure changes and avoids dependence on motion. Opening and closing clean the mask. Contours are filtered by area in square metres, aspect ratio and rectangular fill. Fill is a geometric quality score, not a probability.
3. For regions wider than split_width in metres, the detector divides the long axis into seed intervals, selects high-distance interior pixels in each interval and floods the binary silhouette using marker-based watershed. This handles a flat distance ridge when two adjacent cartons have no gap. It assumes a single row and a configurable upper bound on carton length.
4. Centroids and boxes use rectified world coordinates. A constant-velocity Kalman filter predicts position between observations. Hungarian assignment combines normalized distance and one minus IoU, rejecting distances beyond gate_m. Three total hits confirm a track. Missed tracks remain lost for up to ten frames and can recover the same monotonically allocated ID. Each track retains at most 20 observed positions. The internal motion state is used only for association and filtering.
5. A track arms upstream of the deadband. Only a confirmed observation on the downstream side can emit an event. Direction -1 reverses this rule. Lost predictions cannot trigger counts. The counter retains armed and counted state through short gaps and discards retired IDs. The deadband delays events slightly and a clip ending inside the band can miss a crossing.
6. The overlay projects rectified bounds and trails back to image pixels. Active means currently observed and confirmed. Processing FPS is cumulative. The pipeline streams frames to mp4v and writes events incrementally. Only the evaluator retains per-frame numeric predictions for offline comparisons.

## Evaluation

The initial settings were selected using normal footage. No subsequent scenario-specific tuning was applied. The evaluator processes normal first and then the other MP4s in assets/input. It expects matching JSONL files and validates decoded 1280 × 720 exports. Inference receives only frames and camera calibration. Scenario names select files in the evaluator and never control the algorithm. Evaluation reads labels after each inference run finishes.

Counting accuracy is 100 × max(0, 1 − absolute error / true count). Event matching uses one-to-one Hungarian assignment within 0.20 s of the annotated crossing, independent of identity. Precision and recall divide matches by predicted and true events respectively. Undefined ratios are blank. The empty clip had zero false positives. All 51 events matched, yielding precision and recall of 1.0 on every nonempty clip.

For identity checks the evaluator matches projected boxes to objects with visibility at least 0.8 using Hungarian assignment and IoU at least 0.5. It recorded zero switches across 9,930 matched box observations. Only changes on consecutive matched frames count. This measure misses fragmentation across gaps and does not certify every identity.

| Clip | True / predicted | Processing FPS | Mean ms | P95 ms | Export FPS |
| --- | --- | --- | --- | --- | --- |
| normal | 8 / 8 | 213.23 | 4.690 | 5.988 | 42.73 |
| empty_belt | 0 / 0 | 315.87 | 3.166 | 4.304 | 47.78 |
| lighting | 8 / 8 | 207.14 | 4.828 | 6.937 | 39.01 |
| object_slip | 5 / 5 | 231.19 | 4.325 | 6.263 | 41.14 |
| stop_start | 6 / 6 | 213.78 | 4.678 | 6.426 | 40.80 |
| touching | 10 / 10 | 131.11 | 7.627 | 10.078 | 37.03 |
| uneven_spacing | 6 / 6 | 222.77 | 4.489 | 6.538 | 41.60 |
| variable_speed | 8 / 8 | 214.27 | 4.667 | 6.211 | 43.07 |

Processing latency spans rectification through counting. Export FPS includes opening, decoding, inference, observation callbacks, drawing, event writing, encoding and closing. Offline scoring and output verification are excluded. Source playback remains 30 FPS. See benchmarks/counting_results.csv for the recorded run.

## Failure cases

Unusual packaging colours, warm backgrounds, glare or severe underexposure can defeat HSV segmentation. Long single cartons can split and short touching cartons can merge. Raised tops bias planar centroids and projected boxes near the image edges. Occlusions beyond the retention window, abrupt motion outside the gate or multiple lanes can cause new IDs and missed or duplicate counts. Validate calibration, colour ranges, physical-size thresholds and timing on representative real footage before deployment.
