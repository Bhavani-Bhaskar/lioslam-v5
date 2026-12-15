# LIO version selection

The package defaults to **LocBench V5** because it has the lowest arithmetic
mean of dataset 1 and dataset 2 XY RMSE among the complete recorded runs.
Reference odometry remains evaluation-only and is never an estimator input.

## Recorded causal XY RMSE

| Recorded run | Dataset 1 (m) | Dataset 2 (m) | Two-dataset mean (m) | Interpretation |
|---|---:|---:|---:|---|
| V1 baseline | 0.411509 | 2.411961 | 1.411735 | Original scan-to-scan baseline |
| Improved V2 | 0.393335 | 1.172252 | 0.782793 | Stable scan-to-local-map LIO |
| Final V3 label | 0.390637 | 1.183229 | 0.786933 | LIO still uses the V2 estimator path |
| V4 all-core | 0.393400 | 14.177677 | 7.285539 | Rejected nondeterministic evidence |
| V4 single-core | 0.393262 | **1.171181** | 0.782221 | Released stable V4 evidence |
| V5 fixed-lag | **0.390104** | 1.171836 | **0.780970** | Best combined XY RMSE; experimental |

No version wins every metric. V4 single-core is 0.000655 m better on dataset 2
XY RMSE and has better yaw and one-second relative-motion errors. V5 has the
best two-dataset mean XY RMSE, best dataset 1 XY RMSE, lower orientation RMSE on
both datasets than released V4, and lower endpoint XY error on both datasets.
V1 has lower XYZ RMSE but much worse XY localization, especially on dataset 2.

## What the package contains

- `estimator.py`: released V4 causal estimator built on the V2 local-map path.
- `estimator_v5.py`: V5 fixed-lag extension copied and adapted from LocBench.
- `config/version_4.json`: explicit released V4 configuration.
- `config/version_5.json`: explicit V5 configuration.
- `config/default.json`: V5 defaults.
- `versions.py`: strict version-to-estimator dispatch.

## Reproducibility boundary

The metrics above are existing LocBench development evidence. Copying the
algorithm and parameters into this standalone ROS 2 package does not by itself
prove that a new run will reproduce the same values. V4's released comparison
used one BLAS/OpenMP thread and a pinned CPU core because the long online
calibration and registration feedback chain was numerically schedule-sensitive.
