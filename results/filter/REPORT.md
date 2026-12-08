# Event-time filter study

We evaluated **5,000 held-out trials**: 1,000 independent seeds in each of five frozen conditions, after a disjoint 60-trial pilot. Every policy within a trial used the same underlying state, clock, jumps and observations. All attempts completed. No observations, estimates or failed attempts were excluded from the planned scoring.

## Models and estimands

The two-dimensional diagonal Ornstein–Uhlenbeck fixture has known constant input and scalar channel-dependent Gaussian measurements. At an event, draw an independent Gaussian physical jump conditional on its channel and the path's mode, then measure the post-jump state. Every observation event is also a jump-clock event in this fixture; this is a deliberate model coupling, not assumed in the standalone Hawkes or Van Loan APIs. Score at each integer second from 1 to 10, rather than weighting by event count. If an event coincides with a score, score the posterior. All trajectories start with zero excitation: subcritical model parameters, not stationary-start samples.

We compare four estimates:

- **Fixed KF:** the exact linear-Gaussian filter for one hypothesized regime and known history, with Joseph-form updates. In the unknown-regime test it fixes the lower excitation hypothesis and its associated jump means. It has no access to the true regime.
- **Bootstrap PF:** 96 sampled state/regime particles, conditional-Gaussian transitions, full event-time and mark likelihoods, and systematic resampling at event times when ESS drops below half. The finite regime label stays fixed along each particle; its excitation matrix is propagated from observed history under that hypothesis. There is no generic parameter learning or switching model.
- **Exact mixture:** two exact conditional KFs and normalized regime weights. An event of type l multiplies weight by pre-event λ_l and the predictive mark density; a silent interval contributes exp(−∫Σ_m λ_m dt). The terminal silent segment is also counted. This is an oracle for the posterior in the deliberately finite model, not a filter informed about the sampled regime.
- **Marks-only mixture:** same dynamics, channels, elapsed time, and mark treatment as the exact mixture, without the point-process likelihood terms. This isolates the incremental use of arrival and nonarrival likelihoods from the much larger benefit of allowing more than one hypothesis.

For equal fixed intensities across state particles, the point-process multiplier cancels and the exact KF conditions on the observed times. Thus a fixed excitation misspecification can harm intensity estimates without changing the state posterior if the conditional state and mark models remain correct. In the unknown-regime fixture the regime affects both intensities and mean jump sizes, so the timing contributes information about the physical state.

For each trial, RMSE is the root mean square error pooled over the two coordinates and ten scoring times. The table averages trial RMSEs (not the square root of an average across trials). Coverage is the fraction of componentwise mean ±1.95996 posterior standard deviation intervals covering truth. For a mixture or PF this is a moment interval, not necessarily a 95% posterior quantile region. Normalized innovation squared is scalar per mark (target mean 1 under the calibrated single-mode null). ESS is recorded before resampling and unavailable in event-free trials.

## Results

| Condition | Trials | Mean events | Fixed KF RMSE | Bootstrap PF RMSE | Exact mixture RMSE | Marks-only RMSE | KF/PF coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Poisson | 1,000 | 12.43 | .11246 | .11365 | .11246 | .11246 | 94.85% / 93.90% |
| Subcritical | 1,000 | 19.64 | .11272 | .11384 | .11272 | .11272 | 94.98% / 93.93% |
| Near critical | 1,000 | 74.07 | .11771 | .11948 | .11771 | .11771 | 95.26% / 94.19% |
| Fixed excitation mismatch | 1,000 | 71.64 | .11812 | .11982 | .11812 | .11812 | 94.98% / 94.02% |
| Unknown regime | 1,000 | 42.03 | .24263 | .12117 | .11868 | .12052 | 65.78% / 93.64% |

In the unknown-regime condition the paired PF−KF mean difference was **−.12146** (pointwise paired 95% t interval **[−.13013, −.11278]**). The *exact* mixture ablation isolates a smaller timing contribution: full−marks-only **−.001840**, **[−.002364, −.001316]**. The finite PF still trailed the exact full-information mixture by **.00250** RMSE. The measured gain against the fixed KF is not attributable just to event timing: the multiple-hypothesis state model also matters. The final posterior mass on the true regime averaged 99.39% (PF), 99.99% (exact timing mixture), and 98.48% (marks-only mixture). This strong classification is specific to the two distinct synthetic hypotheses.

In the known-state-model cases the KF was slightly better than the finite PF, as expected given the Gaussian model. A wrong Hawkes kernel gave 2.4432 arrivals/s intensity RMSE in the mismatch trial arm even though the two filters' conditional state dynamics remained valid. Unknown-regime PF intensity RMSE averaged .1194 arrivals/s versus .8413 for the nominal KF. The average pre-resampling ESS fraction ranged from .611 to .632 across the cases. Unknown-regime mean normalized innovation squared moved from 2.612 (fixed KF) to 1.027 (PF). See the machine summaries for all per-condition pointwise intervals, diagnostics and timings.

## Verify and reproduce

From repository root with installed Python dependencies:

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=python python -m unittest discover -s tests -p test_filter_reference.py -v
OPENBLAS_NUM_THREADS=1 PYTHONPATH=python python -m edfc.experiments.paired_filter_benchmark --phase pilot --out scratch/filter-replay
OPENBLAS_NUM_THREADS=1 PYTHONPATH=python python -m edfc.experiments.paired_filter_benchmark --phase evaluation --out scratch/filter-replay
```

Use the same `--config` (default: `configs/frozen_filter_eval.json`). The pilot and final study use disjoint preselected seeds. No values in that file changed between the pilot and held-out evaluation; this is a timestamped engineering protocol, not an external preregistration. Each run writes the per-trial CSV, config SHA, machine-readable summary and separate combined runtime. The timing includes synthetic path generation and all filters, so it is not a filter-only latency estimate. Reproduce the per-trial CSVs with the commands above. On the evaluated Linux runtime (Python 3.12, NumPy 2.3.5, SciPy 1.17.0) their SHA-256 digests were:

- Pilot: `ec8f14e7d1394f86cf38f8170dd86addcaf5b740fd81c4f81cc6e18c1b3033b8`
- Held-out: `1aabfb9e12c6b9fd6da6dcff6a0865c89e48ca8f02216108c4cad61931c344c0`

The 17 focused tests include exact Poisson RNG parity, subcritical mean after burn-in, unequal-decay cross-excitation against the direct history sum, the silence integral, the conditional forecast against ODE integration, Van Loan against quadrature and a scalar closed form, Joseph updates against information form, and one-event prior/mark/post-event-gap evidence against a direct Bayes calculation.

Numerical references: [Hawkes (1971), mutually exciting processes](https://doi.org/10.1093/biomet/58.1.83); [Ogata (1981), thinning for point processes](https://doi.org/10.1109/TIT.1981.1056305); [Van Loan (1978), matrix exponential integrals](https://doi.org/10.1109/TAC.1978.1101743).
