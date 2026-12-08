# Pure C++ hot-loop characterization

This is a numerical replay fixture, not a time-to-action claim for live market or sensor deployments. For each state dimension 2, 4, 8 and MPC horizon 10, 20, 40, compare two executions of the **same** C++ kernel and generated events: a standalone executable timed with `steady_clock`, and a Python loop calling the pybind11 wrapper on every event. The wrapper returns action, iteration count, and success. Python-dispatched elapsed time includes its timer, wrapper, tuple creation and ordinary scheduling; the measurement difference does not isolate binding overhead.

The replay draws deterministic seeded times and channels from a multivariate Hawkes process. It uses archived synthetic marks generated once, not a physically closed-loop simulator. State propagation and covariance increments for the diagonal linear diffusion are computed exactly for every recorded interval **before** timing. The numeric QP uses a fixed dense condensed Hessian from single-input linear prediction with a box bound; a fixed excitation-to-predicted-load map is a fixture proxy, not an estimated market or machine model. Cholesky factorization, allocations and fixture generation are excluded. The measured path includes the time update and measurement update, Hawkes decay and excitation jump, QP gradient assembly, ADMM solve, and selection of the first bounded input. The scalar Kalman covariance rank-one update is algebraically the Joseph update for the exact optimal gain.

The ADMM initialization retains the primal split variable and scaled multiplier from the previous solve. Both documented primal and dual residuals must be at most 1e-7; the cap is 400 steps. The projection bounds the returned first input; a capped solve is counted as a failure even if the projected action is feasible. The low-amplitude baseline runs apart from three predeclared impulse-labeled observations per 313 events. “Jump” means those synthetic events, not those with an observed latency or iteration spike. “Calm” includes all others. Record both series irrespective of their iteration counts; check how often any bound was active.

Before timed runs, an independent NumPy Joseph replay and SciPy L-BFGS-B solve audit the precomputed propagation, state, excitation, QP gradient and resulting bounded plan. A separate pure C++ validation pass checks covariance and projected KKT residuals. Each timed C++ loop keeps Eigen's runtime malloc guard active across 2,000 warm-ups and every measured event. The full time is unnested, and the two component latencies come from a separate reproducible replay with distinct clock reads. The pybind version guards each kernel call, while its setup and output tuple do allocate. This is not an operating-system malloc or scheduling guarantee. Linux affinity pins to one allowed logical CPU if enabled; it neither isolates the CPU nor strips scheduler outliers. No deadlines are guaranteed; retain every sample, including any at or beyond 15 microseconds.

## Run

Build the optional `edfc_hotloop` extension and `edfc_hotloop_audit` executable using the same CMake configuration as [the baseline native module](../README.md). From the repository root:

```sh
cmake --build build/native --target edfc_hotloop_audit edfc_hotloop
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=python:build/native \
  python -m edfc.experiments.hotloop_audit \
  --binary build/native/edfc_hotloop_audit --events 100000 \
  --out results/hotloop/audit.json
```

Use `--cpu none` to leave affinity unchanged, or pass an allowed logical CPU. The CTest entry `edfc_hotloop_smoke` exercises all nine sizes with 100 timed events each; it does not qualify a latency target. An MSVC multi-config build uses the Release subdirectory and syntax noted in the baseline instructions, and is not covered by this Linux audit.
