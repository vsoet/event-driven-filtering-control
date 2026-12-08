# Event-Driven Filtering & Constrained Optimal Control under Point-Process Arrivals

Can when observations arrive improve estimation and decisions? This project tests that question in a synthetic Hawkes-driven simulator, a capped inventory problem, and a damped bench rotor.

| Study | Verified result |
|---|---|
| Filtering | 5,000 held-out trials, all completed. In the unknown-regime case, mean per-trial state RMSE fell from **0.24263** for a fixed-model Kalman filter to **0.12117** for the bootstrap particle filter. The exact mixture ablation found a much smaller incremental timing benefit: **0.12052 → 0.11868**. For correctly specified models, the exact Kalman filter slightly outperformed the finite-particle approximation. |
| Constrained control | 64 paired seeds per track. Both mean cost differences favored the intensity-aware policy, but **neither 95% paired interval excluded zero**. Across 7,680 decisions, neither controller violated its stated limits or used a fallback. |
| C++ benchmark | Median native event-to-action was **24.9 µs**, compared with **1,137.0 µs** for the Python reference on the same small audited problem. Native p99 was **258.6 µs**. This is not a real-time or deployment guarantee. |

[Working paper (PDF)](reports/working_paper.pdf) · [Reproduce the studies](docs/reproduction.md) · [Mathematical model](docs/mathematical_model.md) · [Benchmark protocol](docs/benchmark_protocol.md) · [Roadmap and closeout](docs/roadmap.md)

## Evidence

- [Filtering report and analysis](results/filter/REPORT.md), including the paired timestamp-versus-marks-only ablation. Frozen config: [filter](configs/frozen_filter_eval.json).
- [Inventory/rotor control and independent reference](results/control/method.md). Frozen config: [control](configs/frozen_control_eval.json).
- [Native build and tests](cpp/README.md) and [latency summary](results/native/latency.json). This benchmark excludes the end-to-end PF driver.
- [Executive summary source](website/index.html) and deterministic SVG figures.

The size of the filter improvement depends on the two synthetic mode hypotheses, changes in the conditional jump model, and use of timestamps; it should not be attributed to timestamps alone. No live order routing, trading-performance claims, hardware deployment, or general deadline guarantees.

## Extended evidence

[Recorded replays, 4,000 paired stress episodes and pure C++ scaling](https://vsoet.github.io/event-driven-filtering-control/flagship/) · [Interactive Hawkes playground](https://vsoet.github.io/event-driven-filtering-control/playground/) · [Reproduce the flagship extensions](docs/flagship.md)

These are separate from the frozen baseline above: a recorded AAPL session and two EuRoC windows, a hidden-excitation stress comparison with paired mean and tail risk, and a preallocated native timing audit.
