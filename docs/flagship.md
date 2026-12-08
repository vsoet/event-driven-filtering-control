# Extended evidence: recorded replays, paired stress, and native scaling

[Read the live companion](https://vsoet.github.io/event-driven-filtering-control/flagship/) · [Try the playground](https://vsoet.github.io/event-driven-filtering-control/playground/) · [Original paper and baseline](../README.md)

These extensions leave the original synthetic release and six-page working paper intact. They do not establish live trading performance, visual odometry, hardware control, or a deterministic real-time deadline.

| Addition | Evidence |
|---|---|
| Recorded market | [LOBSTER sample replay and held-out scores](../results/recorded_market/), with last-quote persistence and an explicit synthetic inventory unwind. |
| Recorded sensors | [EuRoC replay and numerical parity](../results/recorded_sensor/), including periodic vs. adaptive schedules at equal pose-packet counts. |
| Paired stress | [4,000 paired episodes, conditional risk, and HJB slice](../results/stress/). Check mean and tail metrics separately. |
| Native hot loop | [C++ scaling audit](../results/hotloop/) across three dimensions and three horizons. Binding-inclusive and pure-core numbers time different boundaries. |
| Browser | [Source](../website/playground/) for a client-side teaching model. The independent deterministic check is `node tests/test_playground.cjs`. |

The physical data streams are fetched or supplied locally and checked by hash. No vendor quotes, exchange message rows, camera frames, raw IMU, or mocap recordings are bundled. The published figures and JSON summaries are derived research outputs. The control tapes and all stress scores are simulated.

Run each experiment from the repository root using the command in its result report. Build the optional C++ extension using [the native build guide](../cpp/README.md) before requesting native replay. The Python fallback, where exposed, is not accepted as evidence of a native run. Regenerate the companion with `python reports/refresh_flagship.py`. After updating the HJB slice CSV, run `python -m edfc.stress_plot` and copy `results/stress/hjbsurface.svg` to `website/flagship/assets/hjb-surface.svg`.
