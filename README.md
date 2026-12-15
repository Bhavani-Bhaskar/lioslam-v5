# lio_slam

`lio_slam` is a ROS 2 Python package containing the standalone LocBench V4 and
V5 LiDAR-IMU odometry pipelines. V5 is the default because it produced the
lowest combined XY RMSE across the two recorded LocBench datasets. The source has been separated into small modules,
given descriptive entry points, and documented so that the data flow can be
followed without reading the original compact scripts.

This is a custom, loosely coupled LIO prototype. It uses scan-to-local-map ICP,
bias-aware IMU preintegration, online LiDAR/IMU rotation calibration, causal
SO(3) attitude fusion, keyframes, and a retrospective LiDAR/IMU factor graph.
It is not a full implementation of LIO-SAM or FAST-LIO.

## Module guide

- `data.py` extracts LiDAR, IMU, reference odometry, and static mounting data
  from an MCAP ROS bag.
- `sensors.py` contains rotation calibration and optional constant-twist deskew.
- `registration.py` wraps local-map and loop-verification ICP.
- `estimator.py` owns the V4 causal LIO state, IMU biases and preintegration,
  local map, keyframes, and factor graph.
- `estimator_v5.py` adds the fixed-lag pose, velocity, and IMU-bias optimizer.
- `versions.py` validates V4/V5 configuration labels and constructs the matching estimator.
- `live_node.py` connects the estimator to ROS topics and publishes odometry.
- `pipeline.py` runs extraction, offline replay, and evaluation.
- `evaluation.py` compares a completed run with reference odometry.
- `view_trajectory.py` animates saved trajectories or plots live ROS odometry.

Reference odometry never enters `LioEstimator`. It is used only in evaluation
and visualization.

See `docs/VERSION_SELECTION.md` for the V1-to-V5 result comparison and the
reason V5 is the default while single-core V4 remains available.

## Build

From the workspace root:

```bash
cd /home/bhaskar/robot_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select lio_slam
source install/setup.bash
```

The Python runtime also needs NumPy, SciPy, Open3D, and Matplotlib.

## Replay a bundled trajectory

Dataset 1 at normal recorded speed:

```bash
ros2 launch lio_slam trajectory_replay.launch.py dataset:=1 speed:=1
```

Dataset 1 at 2x or dataset 2 at 5x:

```bash
ros2 launch lio_slam trajectory_replay.launch.py dataset:=1 speed:=2
ros2 launch lio_slam trajectory_replay.launch.py dataset:=2 speed:=5
```

`speed` accepts any positive number, including decimal values such as `0.5` or
`1.5`. The viewer fixes its bounds to the complete route before playback, so
the whole trajectory remains visible as the predicted and reference paths grow.
The plot requires a desktop display.

The same viewer can be run without a launch file:

```bash
ros2 run lio_slam trajectory_viewer --dataset 2 --speed 5
```

To replay a different evaluator-generated CSV:

```bash
ros2 run lio_slam trajectory_viewer \
  file /absolute/path/to/trajectory.csv --speed 2
```

## Run the live estimator

Start the estimator before playing the bag:

```bash
ros2 launch lio_slam live_lio.launch.py use_sim_time:=true
```

Then play a bag with simulated time in another sourced terminal:

```bash
ros2 bag play /absolute/path/to/bag --clock
```

The default inputs are `/point_cloud_raw` and
`/zed2i/zed_node/imu/data_raw`. Predicted odometry is published on
`/lio_slam/odom`.

The default is V5. To run the controlled V4 implementation instead:

```bash
ros2 launch lio_slam live_lio.launch.py use_sim_time:=true \
  config:=$(ros2 pkg prefix lio_slam)/share/lio_slam/config/version_4.json
```

To launch the estimator and live predicted/reference visualization together,
provide the metadata created during extraction:

```bash
ros2 launch lio_slam live_visualization.launch.py \
  metadata:=/absolute/path/to/cache/metadata.json
```

Start the bag after the viewer has opened. The live display aligns the first
nearly simultaneous predicted/reference pair for visualization only.

## Offline pipeline

Extract a new cache. The destination must not already exist:

```bash
ros2 run lio_slam lio_slam_pipeline extract \
  /absolute/path/to/bag /absolute/path/to/new_cache
```

Replay and evaluate it. Results default to `lio_slam_results/` under the
terminal's current directory:

```bash
ros2 run lio_slam lio_slam_pipeline all \
  /absolute/path/to/new_cache --run-id first_run
```

Use the explicit V4 configuration for a released V4 comparison:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
taskset -c 6 ros2 run lio_slam lio_slam_pipeline all \
  /absolute/path/to/new_cache --run-id v4_single_core \
  --config $(ros2 pkg prefix lio_slam)/share/lio_slam/config/version_4.json
```

Use `--output-root /absolute/path/to/results` to choose a different result
directory. A run ID is never overwritten.

## Evidence boundary

The bundled CSVs are visualization inputs from earlier LocBench development
runs. Dataset 2 is an imported V2 display trajectory, not a fresh V4 replay by
this ROS package. `/odom` is an available reference rather than independently
certified ground truth. Live throughput, covariance quality, and production
accuracy are not certified by the included replay artifacts.

## Version selection and evidence

V5 had the lowest two-dataset mean XY RMSE in the recorded LocBench results.
The released V4 run was executed with one math thread on one pinned CPU core;
its dataset 2 XY RMSE was marginally lower than V5, and it retained better yaw
and one-second relative-motion errors. An earlier all-core V4 dataset 2 run that
reached 14.18 m XY RMSE is rejected evidence and is not the released V4 result.

V5 remains an experimental accuracy variant. It preserves V4 registration and
adds a six-keyframe fixed-lag graph. Graph position corrections are smoothed
before entering causal output, optimized biases feed future preintegration, and
the graph does not modify the ICP map.

## V4 additions

V4 preserves the V2 scan-to-map position path and adds four IMU components:

- Bias-aware gyroscope and accelerometer preintegration between scans and keyframes.
- Low-dynamic gyro and accelerometer bias updates with strict motion gates.
- SO(3) fusion of the gyro attitude prediction and accepted LiDAR attitude.
- A sparse keyframe factor graph with LiDAR pose factors and IMU rotation,
  velocity, and position factors. Its optimized trajectory remains separate
  from the causal odometry published by the ROS node.

Offline results now include `accel_aided`, `gyro_biases`, and `accel_biases` in
`states.npz`, plus factor counts and optimizer diagnostics in `runtime.json`.
