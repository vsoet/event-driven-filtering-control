# Planned benchmark protocol

This is a preregistration draft; model constants, seeds, the exact grid and thresholds will be committed as frozen JSON before held-out trials are opened.

| Experiment | Locked comparison | Report |
| --- | --- | --- |
| Filtering | Async Kalman/EKF vs bootstrap or auxiliary PF; same truth, arrivals and observations on each seed | State RMSE, coverage, innovation calibration, ESS, failures and elapsed time |
| Stress conditions | Poisson limit, matched subcritical bursts, near-critical bursts; separate excitation mismatch and unknown-regime tests | Per-condition differences and paired intervals; no silent exclusion of failed seeds |
| Control | Finite-horizon reference on its tractable model, nominal QP MPC, intensity-aware QP MPC | Cost gap relative to a comparable reference, hard-cap/torque violations, turnover/effort, solve statuses |
| Native timing | Equivalent Python and C++ paths, verified before timing | Cold and warm separated; p50, p95, p99, max, deadline misses and allocations, with hardware and workload |

Use 1,000 predeclared paired seeds for the final estimator comparison, after a disjoint pilot. Separate RNG streams for arrivals, diffusion, jumps, observation noise and each algorithm's internal randomness. For closed-loop comparisons share exogenous random streams, not realized plant observations (the latter can depend on the controller). Run matched modes on the same archived inputs for filter-only timing. Record admission, solver failures and infeasible states; never convert a failure to a zero-cost sample.

Hold out all evaluation seeds from tuning. Publish commands and dependency pins with each milestone. No speed, profitability or deployment claims without matching evidence.
