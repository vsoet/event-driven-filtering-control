# Hidden-excitation stress evaluation

**Verdict.** In both clustered comparisons the intensity-aware controller lowered mean synthetic loss at the requested significance threshold on the paired mean test. This was not a joint tail/drawdown improvement. In finance, 99% upper CVaR and peak-to-trough drawdown both worsened. The rotor's CVaR difference was inconclusive and its observed worst deflection drawdown rose slightly. Calm differences were small, not verified equivalent. The result argues against promoting this mean-forecast controller as a tail-risk control.

| Track and regime | Nominal → aware mean loss | Aware − nominal paired 95% CI | Mean test p | Upper 99% CVaR | Largest episode drawdown |
|---|---:|---:|---:|---:|---:|
| Inventory, calm | 0.16396 → 0.17031 | [+0.00264,+0.01007] | 8.18e-4 | 0.66314 → 0.68479 | 0.72112 → 0.72174 |
| Bench rotor, calm | 0.67819 → 0.67596 | [−0.00394,−0.00051] | .0110 | 4.20437 → 4.09527 | 1.33785 → 1.32478 |
| Inventory, clustered | 0.15146 → 0.04970 | [−0.13413,−0.06940] | 9.86e-10 | 0.80510 → 1.30063 | 0.83783 → 1.59282 |
| Bench rotor, clustered | 3.08013 → 3.03988 | [−0.04945,−0.03105] | 3.51e-17 | 68.30648 → 67.99289 | 5.23537 → 5.24671 |

Units are model units and differ across tracks. There were 1,000 paired episodes in each table cell, 8,000 policy runs and 240,000 decisions in total. No modeled inventory-cap or applied-torque violations and no solver fallbacks were recorded. Clustered aware decisions at the configured limit increased from 0 to 46 (inventory) and 8,804 to 9,652 (rotor); this does not establish saturation prevention. The clustered finance policy improves the mean while winning only 47% of episodes and worsening the upper tail. The difference in clustered upper 99% CVaR has paired bootstrap intervals [+0.245,+0.659] for inventory and [−0.780,+0.211] for rotor. See summary for episode drawdown tests, not p-values on the single sample maxima.

## Hidden switch and causal forecasting

The prior has 50% mass on no switch and distributes the rest equally among the four specified switch decisions. The calm cohort never switches; the clustered cohort switches independently of arrivals at one of those possible decisions, sampled uniformly. The switch time is never input to either policy. Scale the entrywise branch-mass matrix by a common factor so its spectral radius is 0.25 or 0.85 as appropriate. Both modes use common edge decay: the switch changes increments on subsequent arrivals and leaves accumulated excitation continuous. The account and rotor consume identical marked arrival streams across policies, with initial conditions matched and no independent execution noise.

The nominal predictor has the same model and prior, uses the clock, and integrates the future prior mixture without observing the event stream. The aware predictor evaluates the exact marked-arrival likelihood for each permissible switch time, including the survival likelihood over no-event gaps. At each decision it projects all hypotheses across the horizon under the deterministic future rate-expectation ODE, accounting for possible future switches, then weights by the current posterior. Expected future rates include offspring of future events. Forecasts can differ due to estimated excitation even before the end of the possible switch window. Plant state is known equally to both policies to isolate forecasting, not to model combined filter/control robustness.

The environment label, future burst realization, and switch timestamp are not available to the controllers. Average last-decision switch posterior is 0.329 (calm) and 0.665 (clustered); it does not perfectly classify individual episodes. Both controllers minimize the same risk-neutral quadratic forecast objective with the same constraints and horizon. The experiment does not use a CVaR objective or tighten constraints adaptively.

## Risk statistics

Loss uses the model's running and terminal penalties, execution cost, and realized signed flow charge for finance. Finance's separate marked equity account starts at zero, adds the interval-head inventory times the mark change (negative of the signed flow charge per unit inventory), and deducts execution cost; the inventory change itself is exchanged at the terminal-bin mark with no extra mark-to-market P&L. Quadratic risk penalties are not booked to cash equity. Finance drawdown is the largest drop from a prior marked high water mark, not a live return metric. The rotor counterpart applies the same high-water-mark operator to negative absolute angular deflection, so its unit is angle and it measures a deterioration in tracking rather than financial equity.

The reported upper CVaR is exactly the mean of the ten greatest losses in each 1,000-path sample. Bootstrap differences resample pair indices with replacement (2,000 replicates), recompute both tail statistics in every draw and take percentile intervals. With ten order statistics the tails remain noisy. Paired t intervals and two-sided p-values apply to episode loss and episode drawdown means, unadjusted for multiple comparisons. A small mean p-value does not imply improved CVaR or worst path; no formal calm equivalence margin was set.

## HJB boundary slices

For a frozen pressure signal x and frozen vector of intensity estimates, let c be the sum of the signed intensity charge and the declared signal-loading term. In the deterministic scalar inventory model q'=u, with running cost a q² + b u² + c q and terminal p_T q², the exact unconstrained value has quadratic and affine coefficients P,s satisfying, in time-to-go, P'=a−P²/b and s'=c/2−Ps/b with P(0)=p_T, s(0)=0. Hence u*=−(Pq+s)/b. The implementation evaluates both coefficients in closed form and independently checks them by integrating the ODE.

Four panels compare this unconstrained control, one-step feasibility-clipped HJB, nominal MPC that ignores extra channel-0 intensity, and MPC that sees that extra intensity, at each of three fixed pressure signals. Both MPC versions impose bounds through the horizon. Clipping is feasible for the displayed one-step model, not necessarily globally optimal. The surface is not a closed form for a constrained stochastic HJB with evolving intensity or hidden state. A refined constrained Bellman value at central inventory is included as a numerical check in the CSV. In the surface only, the forecast pressure is held fixed to make the analytical question precise. The main evaluation does not freeze future intensity and does not use this surface as a controller.

![Inventory policy boundary slices](hjbsurface.svg)

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=python
python -m unittest discover -s tests -p 'test_stress_control.py'
python -m edfc.experiments.stress_control --out results/stress
python -m edfc.stress_plot
```

The [stress configuration](../../configs/frozen_stress_eval.json) and the shared baseline config were fixed before held-out runs; the disjoint pilot has four seeds per regime. See [summary](summary.json), [paired episodes](trials.csv), and [135 surface cases](hjbsurface.csv). The study is synthetic and uses no live trading or hardware.
