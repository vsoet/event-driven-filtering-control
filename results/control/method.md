# Paired synthetic constrained control

## Models and information

The two models share an input-constrained condensed QP interface. Their clocks and costs are fixed before held-out evaluation in [the frozen configuration](../../configs/frozen_control_eval.json). The branch-mass matrix is the elementwise ratio of excitation to decay; its spectral radius is 0.84560. Each held-out seed supplies one strictly causal two-channel Hawkes trace to both policies and both tracks. The event stream is shared by design; neither policy observes the other's plant state or learns future arrivals. A control is held for a 0.2-time-unit interval; the rotor integrates every irregular disturbance over its remaining fractional interval. Full current simulated state is available to both policies to isolate the effect of forecasting. This is not a joint control/filter robustness claim.

The two policies differ only in the forecast: nominal uses the Hawkes stationary mean intensity, while aware forecasts conditional on the excitation states inferred from past timestamps and channels. The conditional forecast augments the linear ODE for the Hawkes edge expectations with constant 1 and either expected integrated counts or the expected impulse-driven rotor state increment, then takes a matrix exponential. This includes the offspring of future events in expectation and uses no future sampled events.

**Inventory:** q'=u, with hard |q|≤1.2 and |u|≤1.1. Every interval has q² and u² costs plus a signed flow charge proportional to interval-head inventory and realized signed count; it can be a reward. Inventory does not jump on observed arrivals in this simplified model. This is not a venue-specific fill simulator, an Avellaneda–Stoikov limit-order strategy, or an investment result.

**Bench rotor:** angle and angular velocity evolve with physical inertia and viscous damping, bounded input torque, and opposite-sign angular-momentum impulses by channel. Pre- and post-event propagations follow the exact linear model. State and effort are penalized quadratically. This is a benign simulation, not a hardware or feedback stability guarantee.

## Finite-horizon reference

With no flow or caps, the scalar HJB ansatz V(t,q)=P(T−t)q² gives dP/dτ = a−P²/b, P(0)=p_T; the optimal unconstrained rate is −Pq/b. We verify the closed form against numerical ODE integration and check that piecewise-constant discrete Riccati solutions converge as the time grid is refined. For the constrained deterministic fixture, inventory, rate and terminal costs match the same discretized MPC problem. One declared channel-0 event at t=0 seeds the expected-flow trajectory. Independent Bellman recursion uses a covering grid of feasible rates, including boundary controls, at every inventory grid state, and interpolates values at successor states. Four nested resolutions are reported. Full-horizon SLSQP and ADMM independently cross-check the condensed optimization. Report receding-horizon objectives and gaps on this comparable deterministic fixture only; do not present them as regret against a clairvoyant or optimal stochastic HJB.

## QP and numerical checks

Stack the future states as a constant plus a linear map of the candidate controls. Expand quadratic and linear costs into a strictly convex problem with box torque/rate and linear inventory constraints. Scaled ADMM enforces the interval projection and stops on consensus plus stationarity. Solver failure is not a proof of infeasibility; retain the trial and apply a feasible zero-input fallback. The implemented first-action clamp protects the hard limits against rounding; all departures from the numerical feasibility or convergence threshold remain visible. The tests compare a constrained example with independent SLSQP, validate a boundary action and fallback, compare the Hawkes forecast to an independent integration, and check Riccati curvature. Negative finance costs are possible by definition, not a profitability claim.

## Reproduce

From the repository root (POSIX shell):

```sh
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=python
python -m unittest discover -s tests -p 'test_control.py'
python -m edfc.experiments.control_regret_study --pilot --out /tmp/edfc-control-pilot
python -m edfc.experiments.control_regret_study --out results/control
```

On PowerShell use `$env:OPENBLAS_NUM_THREADS='1'; $env:PYTHONPATH='python'` and a writable output directory. See [summary.json](summary.json) for reference diagnostics, gates and the first-seed replay, and [trials.csv](trials.csv) for all held-out policy runs. Intervals are paired Student-t intervals over independent seeds; no correction for comparison across tracks is made.


## Readout of the frozen evaluation

| Track | Matched seeds | Nominal mean cost | Aware mean cost | Paired aware−nominal, 95% CI | Aware lower |
|---|---:|---:|---:|---:|---:|
| Synthetic inventory | 64 | 0.22447 | −0.11601 | −0.34048 [−0.70099, +0.02003] | 33/64 |
| Simulated bench rotor | 64 | 10.54861 | 10.47697 | −0.07165 [−0.16861, +0.02532] | 32/64 |

Both intervals cross zero. The data do not establish a mean-cost improvement on the frozen regimes. No constraint violation or fallback occurred in 7,680 applied decisions. Maximum observed feasibility and stationarity residuals were below 1e−8. Mean absolute input integrals increased from 0.64509 to 1.60353 for inventory turnover and from 2.53244 to 2.66857 for rotor effort. The optional C++ binding test checks 48 condensed finance and rotor programs against the Python solver, including feasibility and stationarity.

On the separate deterministic conditional-mean fixture, the full-horizon objective was 0.24959408 by SLSQP and ADMM; the finest Bellman grid gave 0.24960894. The shorter receding-horizon policies cost 0.29018063 (nominal) and 0.24965932 (aware). This contrast on one known mean path is not an optimum benchmark for the random replay.
