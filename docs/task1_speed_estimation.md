# Task 1 · Calibrated motion measurement

The recordings are synthetic. The system measures signed velocity along the belt's physical x axis in metres per second. It runs on CPU with OpenCV, NumPy and SciPy. No detector weights, scenario metadata or label files enter inference.

## Reproduce from the repository root

Use PowerShell with the Phase 2 assets and the existing Python environment.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python -m task1_conveyor.main --input assets/input/normal.mp4 --calibration assets/ground_truth/calibration.json --output assets/output/normal_annotated.mp4
python -m benchmarks.evaluate_speed
```

The benchmark processes each MP4 in assets/input, regenerates the annotated videos and sidecars under assets/output, decodes the exports and writes benchmarks/speed_results.csv and benchmarks/task1_summary.json. Phase 3 counting benchmarks are retained separately. Running either evaluator replaces the corresponding videos.

For a short preview with visible flow inliers, use

```powershell
'{"window":9,"min_samples":5,"belt_alpha":0.55,"slip_frames":9}' | Set-Content -Encoding utf8 assets/output/motion.json
python -m task1_conveyor.main --input assets/input/object_slip.mp4 --calibration assets/ground_truth/calibration.json --output assets/output/preview.mp4 --headless --show-motion --max-frames 90 --speed-config assets/output/motion.json --metrics-output assets/output/preview.metrics.jsonl --operational-events-output assets/output/preview.states.jsonl
```

MotionConfig in motion_utils.py lists all motion settings. The original --config controls detection, tracking, calibration and counting. The default output stem gains three JSONL suffixes.

- .events.jsonl contains counting events. Override with --events-output.
- .states.jsonl records state changes with previous state, new state, frame index and source time.
- .metrics.jsonl contains one row per frame with timing, belt_mps, belt_valid, confidence, inlier count, state, cumulative count and tracks. Each track carries an ID, tracking state, projected pixel bounds, speed_mps, validity, slip_delta, slip_pct and status. Null measurements appear as N/A in the overlay.

## Geometry and time

The inverse camera homography maps image pixels onto the 4 × 1.2 m belt plane. Rectification samples the plane at 160 pixels per metre by default, so both flow endpoints map to metres by dividing their rectified coordinates by the sampling density. Source times come from OpenCV's decoded presentation time in milliseconds. Missing or non-increasing times fall back to the source frame rate. Processing time never supplies a velocity denominator.

## Individual objects

Raised tops pull projected centroids away from the physical footprint. For speed only, the detector measures the longitudinal midpoint of a strip between 84% and 96% of the segmented silhouette height near its belt contact edge. The original centroid, bounding box, tracker and counter retain their Phase 3 roles. A track's observation comes from its assigned detection. Clipped boxes near the ROI edge, lost predictions and unsupported measurements cannot produce a valid speed.

For each ID, retain the last nine accepted (time, x) samples. Reject jumps exceeding 3 m/s plus 12 mm of position tolerance. Restart after gaps over 180 ms. With at least five samples, compute (x_j − x_i) / (t_j − t_i) for pairs separated by at least half the sample count rounded down. Take the median and smooth with an exponential moving average using 0.65 weight on the new value. Small magnitudes below 0.035 m/s become zero. Only confirmed observations are reported. Expired IDs lose their histories.

## Independent belt measurement

The monitor shares the rectified image with detection. It removes foreground pixels and all track rectangles including predicted lost boxes, then erodes the remaining belt mask by 0.10 m with a 12-pixel minimum. Both frames must support a feature. A high-pass grayscale filter reduces the effect of exposure changes.

Shi-Tomasi replenishes up to 100 corners each frame. Pyramidal Lucas-Kanade estimates forward and backward displacements. Reject failed tracks, round-trip errors at least 0.8 pixels, masked endpoints, excessive longitudinal velocities and lateral motion at least 0.12 m/s. Reject longitudinal deviations beyond the larger of 0.055 m/s and three scaled median absolute deviations. At least six surviving features are required. The belt estimate is the median longitudinal velocity, smoothed with 0.55 weight on the new observation. Confidence is the square root of the retained feature fraction multiplied by min(1, inlier count / 25). This is a support score, not a calibrated probability.

Insufficient flow immediately clears the estimate and sets UNKNOWN. Three consecutive measurements at or below 0.035 m/s establish STOPPED. Three at or above 0.09 m/s establish RUNNING. Intermediate magnitudes retain the current state. Object motion never supplies a belt speed.

## Slip

Compute delta = object velocity − belt velocity. Relative slip is 100 × delta / |belt velocity| only at belt magnitudes of at least 0.09 m/s. POSSIBLE_SLIP requires nine consecutive supported observations with absolute delta at least 0.115 m/s and absolute relative slip at least 20%. Missing evidence clears the streak. Other labels are NORMAL, STATIONARY and INSUFFICIENT. In the four-clip pilot, a six-observation threshold produced two one-frame alerts on restart because the object window lagged belt flow. The nine-observation setting applies uniformly across the final benchmark.

## Evaluation protocol

Only the evaluator reads simulation labels. It aligns frame index and source timestamp, then uses one-to-one Hungarian association on image boxes with IoU at least 0.5. Eligible objects have a projected box and visibility of at least 0.8. Numeric IDs play no part in matching. Object coverage divides valid matched observations by all eligible observations, including missed objects. Belt coverage uses all frames. MAE, RMSE and signed prediction-minus-reference bias include valid measurements only, including valid zeros. Comparison uses the current frame label without delay compensation. The simulator labels the next interval while measured displacement spans past samples.

A reference slip is an absolute object-to-belt difference above 0.001 m/s. Slip precision and recall use eligible object-frames. Missed or unavailable alerts on slipping objects count as false negatives. Unmatched alerts are listed separately. Transition latency runs from a true state change to the first matching measured state. Initial acquisition is excluded. A STOPPED prediction during a moving reference frame counts as a false stopped frame, including restart lag.

Processing latency includes rectification, detection, tracking, counting and both motion estimators. Export rate also includes video I/O, drawing, metric serialization and setup. Offline scoring and decode verification are excluded. Online memory is bounded by the current tracks, short histories and image buffers. The evaluator stores numeric errors for statistics.


## Final measurements

All eight exports were decoded in full. Rates and timings are from one CPU run in this Windows workspace.

| Clip | True / counted | Belt MAE (m/s) | Object MAE (m/s) | Object coverage | Processing FPS | Mean ms | P95 ms | Export FPS |
|---|---|---|---|---|---|---|---|---|
| empty_belt | 0 / 0 | 0.00483 | N/A | N/A | 49.19 | 20.33 | 31.16 | 23.54 |
| lighting | 8 / 8 | 0.00471 | 0.01055 | 83.92% | 44.11 | 22.669 | 34.303 | 20.21 |
| normal | 8 / 8 | 0.00466 | 0.01043 | 83.92% | 49.04 | 20.39 | 25.083 | 22.86 |
| object_slip | 5 / 5 | 0.00485 | 0.00963 | 82.83% | 52.19 | 19.16 | 24.749 | 24.13 |
| stop_start | 6 / 6 | 0.00781 | 0.01821 | 74.06% | 50.68 | 19.733 | 24.886 | 23.7 |
| touching | 10 / 10 | 0.00473 | 0.01583 | 73.06% | 43.22 | 23.139 | 27.877 | 21.71 |
| uneven_spacing | 6 / 6 | 0.00472 | 0.01031 | 84.10% | 45.96 | 21.757 | 45.601 | 21.67 |
| variable_speed | 8 / 8 | 0.01173 | 0.02734 | 84.63% | 47.58 | 21.015 | 24.896 | 22.7 |

Across 3600 frames, mean processing latency was 21.024 ms and P95 was 28.227 ms. Aggregate processing throughput was 47.56 FPS and export throughput was 22.50 FPS. The 30 FPS target was met for inference. Annotated export fell short.

Belt coverage was 99.78%. Pooled MAE, RMSE and bias in m/s were 0.006005, 0.017744 and -0.004196.

Object coverage was 80.35%. Pooled MAE, RMSE and bias in m/s were 0.014981, 0.030193 and +0.010337.

The final run counted 51 of 51 crossings with no per-clip count errors. The empty belt produced zero counts. Stop detection took 0.20 s and restart took 0.10 s. STOPPED covered 106 of 112 stopped frames and persisted for three moving frames at restart. All clips began with three UNKNOWN frames.

The slip clip produced 139 true warning frames out of 175 eligible slipping observations. Precision was 100% and recall was 79.43%, including 36 misses during acquisition, persistence checks and edge clipping. No other clip raised a warning. In frame 41 the box measured 0.361 m/s against 0.545 m/s on the belt.

## Tuning and limitations

The first full evaluation produced 23 false slip warnings when touching groups entered the frame. A moving watershed boundary biased the measured contact midpoint. The final rule withholds contact points for all members of a cropped parent contour and preserves their detections for counting. This removed the false warnings and reduced touching coverage from 84.11% to 73.06%. All eight clips were rerun. These are development results on reused synthetic clips, not a held-out validation set.

Smooth or reflective rubber, compression, repeated texture, strong shadows, motion blur, camera vibration and changing exposure can corrupt optical flow. A coherent wrong match can pass the consistency checks. Large occlusions may cause UNKNOWN. Box height, changing segmentation boundaries and calibration error can bias longitudinal measurements. The rolling window delays rapid changes and short slips may never trigger a warning. For dense groups, labels may overlap at the image boundary. Validate on real footage with independently measured motion and the intended edge hardware before deployment.
