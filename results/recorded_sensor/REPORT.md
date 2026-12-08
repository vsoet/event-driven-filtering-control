# Recorded-rate attitude replay: EuRoC V1_01_easy

**Held-out outcome:** a gyro-gated burst schedule did not beat an equal-count periodic baseline. Both consumed 365 pose packets over 60 seconds. Geodesic RMSE was **0.4848° adaptive vs. 0.4441° periodic**, and the adaptive schedule left a **2.110 s** gap instead of **0.220 s**. It concentrated packets during motion but the longer pauses mattered. This is a real-sensor replay with a **synthetic packet schedule**, not an evaluation of the EuRoC sensor network or a claim that a different event policy would improve performance.

## Inputs and causality

- [ETH EuRoC MAV](https://projects.asl.ethz.ch/datasets/euroc-mav/), Vicon Room sequence V1_01_easy, four individually checksum-pinned files from the archive. The code checks bytes before loading, retains integer nanosecond timestamps, and applies the published IMU and Vicon rotations. Only the fixed, decimal-rounded extrinsics are projected to SO(3); there is no fitted alignment.
- Nonoverlapping 60-second windows +10 s (pilot) and +75 s (held-out) relative to the start of common recording. In each there are 12,000 gyro observations at approximately 200 Hz, 1,199 Vicon candidates (plus the initial orientation), and 4,800 untouched Vicon scoring poses from the same tracker. A seeded choice of one of three offsets per five raw Vicon rows jitters the candidate clock around 20 Hz. All routes preserve the actual recorded timestamps and values; the gyro is never resampled onto a uniform clock.
- The adaptive gate uses the norm of the **strictly prior** measured gyroscope row, regardless of whether sensor clocks coincide. On each candidate timestamp the Bernoulli hazard combines an always-positive base rate, gyro-dependent boost above 0.24 rad/s, and a decaying boost from earlier admitted packets. This generates bursty admission on the candidate clock, not a fitted continuous Hawkes point process. It uses no candidate pose value before admission and no held-out pose value anywhere in estimation. Scoring timestamps are read-only queries and do not even split committed propagation steps.
- The primary baseline uses equally spaced candidate ranks and the **same accepted packet count**. It is offline budget matching, not a look-ahead on pose errors; it does use the realized count. Both methods use the same jittered candidate pool and the same scoring grid. The gyro-only row is a deliberately uncorrected descriptive baseline, not a strong alternative state estimator.

## Native filter

A causal SO(3) strapdown nominal propagates the calibrated gyro with its current bias estimate, holding the last observed gyro between actual timestamps. At an admitted orientation, form a right-multiplicative, body-frame log residual, then use three calls to the existing C++17/Eigen two-state, irregular-time Van Loan plus Joseph-update kernel to estimate diagonal local angle-error and gyro-bias corrections. The assumed two-state dynamics on each local axis are `d(delta_theta) = -delta_b dt + sigma_gyro dW` and `d(delta_b) = sigma_bias dV`. Correct the rotation with the group exponential and carry the updated bias. The linear local model neglects cross-axis covariance transport and chart-reset covariance, so this is not the full GSE MEKF, an exact global attitude filter, or a camera/VIO pipeline. No differentiated Vicon rates, accelerometer, hardware controller, or ground-truth bias are used.

The rigorous parity check uses the same causal route with the separate Python/SciPy Van Loan and Gaussian-update implementation. Maximum difference over both native schedules and both windows: **3.36×10⁻¹⁶ rad** in scored attitude, **4.52×10⁻¹⁷ rad/s** in bias components and **1.70×10⁻²¹** in terminal covariance entries.

## Paired results

| 60 s window | Pose updates per fused method | Adaptive RMSE | Equal-count periodic RMSE | Gyro-only RMSE | Adaptive/periodic maximum gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot +10 s | 353 | .5171° | .5299° | 71.98° | 2.150 s / .220 s |
| Held-out +75 s | 365 | .4848° | .4441° | 111.34° | 2.110 s / .220 s |

On the held-out window, 64.7% of adaptive pose packets arrived above the gyro gate threshold, versus 51.2% of periodic packets. 56.3% of adaptive gaps were under 100 ms, versus 0.3% of periodic gaps. The adaptive RMSE also trailed periodic in both high- and low-rate held-out scoring subsets. Its largest held-out error was 2.896°, versus 1.694° periodic. The pilot-versus-held-out reversal makes the limits visible. These are two windows of **one** recording, with serially dependent scores and a shared tracker; they are not independent trials, external Vicon verification, or physical deployment evidence.

## Reproduce

Obtain the cited ASL files into a local directory outside the repository. Use the official archive or the checksum-pinned source in the config. For the exact four-member extraction from a local archive or pinned mirror, see the previously published [EuRoC fetch utility](https://github.com/vsoet/geometric-estimation-control/tree/ba15cf9af658a2bef458d34945c0322c69c6235b/experiments/euroc-attitude). The raw sensor/calibration files and score traces are not included in this repository.

From this repository root, after building the C++ module with CMake against Eigen 3.4 and pybind11 2.13:

```bash
export PYTHONPATH=python:/absolute/path/to/native-build
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -p test_recorded_sensor.py -v
python -m edfc.experiments.recorded_sensor --data /path/to/extracted --out scratch/recorded_sensor.json
```

All six focused tests passed, including withholding both pose values and score-query timing from the filter. Two complete recorded replays produced byte-identical aggregate JSON on Linux with GCC 14.2, Eigen 3.4.0, and pybind11 2.13.6. Floating-point last digits may vary across toolchains.
