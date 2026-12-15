# Standalone LIO-SLAM pipeline: completed dataset 1 replay

## Data and processing path

The ROS 2 MCAP recording `data_collection_2026_06_03-17_53_08` was extracted into this folder's `results/cache/dataset_1`. Its 969 LiDAR scans, 9,839 raw IMU messages, and 5,878 `/odom` reference messages are kept in separate sensor and reference files. The extraction was checked against LocBench's existing cache: scan, IMU, event, reference, and point arrays match exactly.

This document records the earlier completed V2 replay and its measured values. The package code has since been upgraded to V4. V4 retains the same scan-to-local-map registration path and adds bias-aware IMU preintegration, causal SO(3) attitude fusion, accelerometer constraints, and a LiDAR/IMU keyframe factor graph. A new full V4 replay is required before replacing the historical measurements below. `/odom` remains evaluation-only.

## Measured result

The full dataset 1 replay produced 968 valid states from 969 scans; one scan was rejected. It created 69 keyframes, with no accepted loop closures. The causal, 60 Hz evaluation has 5,801 valid samples and **99.88% coverage**. After one first-valid-pose rigid alignment and the recorded static mounting transform:

- XY position RMSE: **0.394 m**
- XYZ position RMSE: **0.810 m**
- Orientation RMSE: **3.464°**
- Endpoint XY error: **0.091 m**
- Mean / p95 isolated scan processing: **57.4 / 113.9 ms**

The saved pose, velocity, angular-rate, timestamp, and acceptance arrays match the original LocBench V2 LIO replay exactly. Small differences in the remeasured output-grid metrics arise because the scan processing time is measured anew and affects when each pose becomes available.

![Predicted and reference trajectories](results/runs/dataset_1/standalone_v2_final/trajectories.png)

![XY error over time](results/runs/dataset_1/standalone_v2_final/error_vs_time.png)

[Watch the growing trajectory](results/runs/dataset_1/standalone_v2_final/trajectory_building.gif) or use the interactive Matplotlib viewer described in [README.md](README.md). Full machine-readable results and the generated per-run report are in [`results/runs/dataset_1/standalone_v2_final`](results/runs/dataset_1/standalone_v2_final/report.md).

## Limits and next steps

This is one development recording and `/odom` is an available reference, not independently certified ground truth. The timings are offline, isolated scan measurements; queueing and live ROS output rate have not been verified. In V4, accelerometer measurements enter preintegration and the retrospective graph, but the live position path remains LiDAR registration based. IMU translation is not calibrated, and deskew is disabled pending scan-timing validation. The next validation should perform a fresh V4 replay, inspect graph behavior separately, and measure the live ROS node and viewer with bag playback.
