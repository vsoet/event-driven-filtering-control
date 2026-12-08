# Real-market validation: recorded NASDAQ order book and trade replay

**Conclusion:** The native event-particle model modestly improved one-second midpoint MAE over the fixed-clock Kalman comparator on 3,452 matched points, but not over simple persistence. Neither filter improved on persistence on spread MAE. Under the frozen research transaction-cost rule, every strategy abstained. Under a separate mandatory-unwind exercise, both filters reduced the simulated cost relative to immediate crossing; their costs differed by barely one cent over 116 shares. This is evidence that the pipeline runs on recorded book and trade events, not evidence of a trading edge or cross-day generalization.

## Source and scope

- [LOBSTER public samples](https://php.lobsterdata.com/info/DataSamples.php) and [output schema](https://php.lobsterdata.com/info/DataStructure.php): AAPL, 2012-06-21, five occupied levels on each side, official NASDAQ Historical TotalView-ITCH sample processed by LOBSTER. The script downloads the [publisher's ZIP](https://php.lobsterdata.com/info/sample/LOBSTER_SampleFile_AAPL_2012-06-21_5.zip) to a local cache and verifies its SHA-256 (`46419dd0d6106be5fcf43600ccd08b2baa5d4cfb76284f1c58773537a3adac50`). The JSON records SHA-256 for both CSV members. No vendor rows, fitted order-by-order paths, or marks are bundled. The [LOBSTER terms](https://php.lobsterdata.com/termsAndConditions.php) govern data use.
- Pair the CSVs by publisher row order as per format; fail on mismatch, backwards timestamps, a halt in the window, or lack of coverage. The full archive has **301,587 aligned rows**, of which **106,412** lie in the 09:30–11:30 ET slice including a one-second terminal buffer. Parse seconds since midnight as integer nanoseconds; price quote units are 1/10,000 USD, and one sample benchmark tick is one cent. The after-message book uses its last row at or before the clock time, consuming all tied events in recorded order. Price gaps between occupied levels are not assumed to equal the tick.
- Book updates reconstruct observed snapshots and five-level displayed size imbalance; only **type 4 visible executions** enter the marked Hawkes input (**6,905** across replay), with aggressor direction opposite the resting order side. Hidden executions (type 5) are not injected as visible order flow. Identical nanosecond stamps are replayed in row order as zero-gap sequential observations, not multiplied into new time intervals. The finite-resolution Hawkes score is a research likelihood approximation around tied trades. This is not consolidated NBBO.

## Timing, leakage checks, and estimators

1. **09:30–09:45 ET:** Estimate low/high Hawkes baselines from visible buy/sell counts grouped by 10-second activity, adjusting for a fixed self/cross branching matrix (spectral radius 0.30). The 3/s decay and dynamic filter scales are research design choices, not estimated dealer parameters.
2. **09:45–10:30:** Fit ridge readouts for one-second midpoint change and next quoted spread, using only observations with labels strictly before 10:30. The native filter's activity estimates may be used to initialize it from the calibration prefix; none of that prefix is scored as a test. Readouts use train-only feature center/scale, identical penalty, and a one-tick floor on forecast spread.
3. **10:30–11:30:** Forecast on the shared 1-second physical clock using only records at or before the origin (same origin time, same target time). Scoring requires valid uncrossed nonempty quotes no older than 2 seconds at both ends; age is since the latest publisher book snapshot, not necessarily since the top price last changed. Forecast losses use a 1-second future **time as-of** mark, never the next event after the target. There are 3,600 scheduled origins and 3,452 fresh/valid matched pairs (86 stale origins; 86 stale targets; overlap means not additive; median snapshot age 254 ms, 95th percentile 1,182 ms among scored origins).
4. Both filters get the same book snapshot and common features (spread, five-level imbalance, recent clipped return and binned visible-trade flow). The fixed-clock diagonal Gaussian filter consumes one signed count and the same return/log-spread measurements at each grid time. It does not consume intra-bin arrival times. The 64-particle joint model moves latent return impulse and log spread conditional on low/high activity; modes carry both Hawkes timing weights and different state dynamics. Two mode-specific excitation filters run in parallel over the same observed tape; particles select the corresponding gap/event likelihood and do not maintain unique excitation histories. The two-state mode transition is sampled per observation gap with the endpoint mode held constant for that gap's likelihood; independent Gaussian clock marks are an approximation. Native C++17/Eigen/pybind11 executes both-mode Hawkes arrival/compensator recursion, particle propagation, weighting and moments, and systematic resampling. Python orders events, generates innovations and mode draws, fits readouts, and applies execution policies. Kalman and readout fitting run in Python. Clock-mark ESS median is **6.83 of 64** (5th percentile **1.73**), so degeneracy is a material caveat, not an endorsement of the phase/mark model. It resampled 7,385 times. The quoted standalone native hot-path timing audit is **separate**, not measured by this replay.
5. Also compare raw persistence (zero expected midpoint change and unchanged quoted spread) and a ridge readout of common book/flow features with no filter. Tests verify that perturbing future events does not alter earlier features, and held-out targets cannot affect the fit. Same-host native replay is byte-identical on two invocations; the Python-reference replay agrees exactly in forecast and execution tables; the descriptive paired midpoint deltas differ only at the final floating-point place. No temporal shuffle or held-out hyperparameter search.

## Paired forecast results

One tick = $0.01 in this historical quote representation. Lower is better.

| Estimator | Mid MAE | Mid RMSE | Spread MAE | Spread RMSE |
|---|---:|---:|---:|---:|
| Persistence | **1.77810** | 3.42102 | **2.53244** | 4.42407 |
| Common features only | 1.84529 | **3.41244** | 2.94462 | **4.10049** |
| Fixed-clock Kalman | 1.88818 | 3.41313 | 2.96022 | 4.11005 |
| Event particle (native kernels) | 1.84675 | 3.41264 | 2.96132 | 4.11045 |

For event PF minus clock KF, paired MAE delta was **−0.04143** midpoint tick and **+0.00110** spread tick. Resampling the 60 one-minute clock blocks (2,000 draws) within this session gave descriptive conditional 95% intervals of **[−0.05267, −0.03049]** and **[−0.00867, +0.01065]**, respectively. Those intervals neither account for choosing this asset/date nor provide an across-session statistical guarantee. Session, split, horizon, and friction are explicit research settings, not a prospective registration.

## Inventory-penalized execution simulation, not a trading result

- **Optional order policy:** Compare a price forecast's inventory-adjusted one-step utility to current half-spread plus $0.003/share commission and $0.001/share additional research slippage. All strategies made zero orders; their cost was $0. The optional result is not evidence of improved P&L. Stale origins suppress orders; quote freshness of the **future scoring target** never gates decisions.
- **Mandatory unwind:** One share of inherited inventory, alternating long/short exogenously, every 30 seconds, with an 8-second liquidation deadline. This is a schedule problem, not opening directional positions. Wait only if the estimated one-step signed price move plus expected half-spread savings exceeds the $0.0005/share²/second holding penalty. On attempted execution, cross observed top of book as-of origin +50 ms, with displayed depth gating, fixed fees and synthetic incremental slippage. Buy/sell fees are symmetric and all policies share the same assumptions; four stale starts were excluded identically. All 116 valid episodes filled under each policy. A miss would be reported and withhold a numeric matched aggregate rather than dropping it. The cost is implementation shortfall relative to the episode's start mid plus inventory penalty.

| Mandatory unwind | Eligible fills | Crossing + fees | Midpoint move cost | Holding penalty | Total |
|---|---:|---:|---:|---:|---:|
| Immediate / persistence | 116 | $9.8790 | $0.1500 | $0.0000 | $10.0290 |
| Common features only | 116 | $8.8040 | −$0.1250 | $0.0885 | $8.7675 |
| Fixed-clock Kalman | 116 | $8.7640 | −$0.1850 | $0.0890 | $8.6680 |
| Event particle | 116 | $8.7590 | −$0.1900 | $0.0885 | $8.6575 |

No queue, exchange priority, hidden fill, reaction to our order, hedging premium, venue selection, or adverse-selection measure is claimed. These synthetic fees and lags are not statements of historical broker terms or execution guarantees. Absence of real orders and profitability claims is intentional.

## Reproduction

From repo root, build the native module as in [the native build guide](../../cpp/README.md) and run:

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=python:build/native \
  python -B -m edfc.experiments.recorded_market --backend native
OPENBLAS_NUM_THREADS=1 PYTHONPATH=python:build/native \
  python -B -m unittest discover -s tests -p test_recorded_market.py -v
# Optional independent backend; keep the registered native artifact unchanged.
OPENBLAS_NUM_THREADS=1 PYTHONPATH=python \
  python -B -m edfc.experiments.recorded_market --backend python --output /tmp/recorded_python.json
```

If the vendor URL is inaccessible, use `--cache /path/to/vendor.zip` for the same verified publisher archive. The raw cache is ignored by Git. Seven targeted tests passed with the native extension loaded on Linux; native parity test skips cleanly without it.
