# Working plan and closeout

| Milestone | Evidence and scope |
|---|---|
| 1. Setup | Reproducible repository, model notes, protocol, and dedicated project workspace. |
| 2. Reference engine | Two-channel exponential Hawkes thinning and exact event-to-event linear propagation in Python. Analytic Poisson and scalar limit tests, independent numerical integrations, and Kalman update tests. |
| 3. Filtering | Finite hidden excitation and state model; 60 disjoint pilot trials, then 5,000 frozen paired trials. Exact finite mixture and marks-only mixture isolate the effect of timing. |
| 4. Control | Finite-horizon analytic quadratic HJB check and independent constrained DP refinement; nominal and intensity-aware QP MPC on 64 paired inventory runs and 64 paired benign bench-rotor runs. Confidence intervals include zero; no advantage claimed. |
| 5. Native port | Scoped C++17/Eigen/pybind11 Hawkes, Kalman, particle and dense QP kernels; cross-language parity, scoped Eigen allocation checks and measured latency. Python remains the reference, including orchestration for the full regime filter. |
| 6. Publication evidence | [Six-page paper](../reports/working_paper.pdf), archived evidence and deterministic figures; [static executive summary source](../website/index.html) ready for GitHub Pages. |

The [benchmark protocol](benchmark_protocol.md) records the preregistered comparison and metrics. The [reproduction guide](reproduction.md) gives clean commands and limitations. No trading, hardware, or hard real-time evidence is claimed.

## Repository map

- `cpp/`: C++ kernels, bindings and native test executable.
- `python/edfc/`: numerical references, frozen experiment runners and deterministic plotting.
- `configs/`: filter and control inputs and seed schedules.
- `tests/`: analytic, independent numerical, invalid-input and cross-language checks.
- `results/`: archived summaries, complete paired trial rows, methods and standalone timing evidence.
- `reports/`: LaTeX source, compiled paper and evidence generator.
- `website/`: static executive site.
