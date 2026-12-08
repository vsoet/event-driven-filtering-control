# Mathematical formulation

## 1. Dynamics and observation clocks

Let x evolve as dx = (A x + B u) dt + Σ dW + Γ dJ, with bounded, piecewise-constant control u. Event k has predictable channel intensity λ_m, timestamp t_k, and a mark y_k = H_m x(t_k) + η_k. The baseline uses independent Gaussian observation noise and a declared post-jump observation convention. Distinguish the compound-jump process J from the observation count N. Start with exogenous arrivals; later add a clearly specified coupling, rather than silently equating the two clocks.

For a nonnegative multivariate exponential Hawkes process define one excitation per directed edge:

- dZ_ml = −β_ml Z_ml dt + α_ml dN_l, with β_ml > 0.
- λ_m(t) = μ_m + Σ_l Z_ml(t−), with μ_m > 0.
- The branching matrix is K_ml = α_ml/β_ml **entry by entry**. Require ρ(K) < 1 for the stationary linear Hawkes model; a simulation started from Z=0 is not initialized in stationarity.
- Between events each Z_ml decays exactly. When channel l fires, increment the entire l-th column by α_ml and use the **pre-event** intensity for the event-time likelihood. The aggregate λ vector does not generally obey scalar exponential decay when β varies by edge.

Use the total current intensity as an Ogata thinning envelope between events: all edge excitations decrease while no event occurs. Test the Poisson limit, event-to-event recursion against the direct history sum, both directions of cross-excitation, and the stationary mean (I−K)⁻¹ μ only after burn-in.

## 2. Inter-event prediction and filtering

For a step Δ, the diffusion-only transition has Φ = exp(AΔ), control map G = ∫₀^Δ exp(As) B ds, and covariance Q = ∫₀^Δ exp(As) ΣΣᵀ exp(Aᵀs) ds. Extract G from the top-right block of exp(Δ [[A, B], [0, 0]]), without inverting A. For the Van Loan convention exp(Δ [[A, ΣΣᵀ], [0, −Aᵀ]]) = [[Φ, V], [0, Φ⁻ᵀ]], recover Q = V Φᵀ. Verify against direct quadrature and stable scalar closed forms. Split intervals at known changes of input and apply known jumps at the declared boundary. An unobserved compound jump generally produces a non-Gaussian predictive mixture; matching moments is not an exact Gaussian posterior.

With linear observations, Gaussian dynamics, and exogenous observed arrival history, the asynchronous Kalman filter is exact conditional on the observed event times; the ED-EKF is its nonlinear or moment-matched extension. With known parameters and complete event history, the Hawkes excitation is a deterministic recursion. To compare against an ED-PF, declare what is hidden: e.g. an unknown bounded excitation regime, with its prior and transition model. A particle filter with the same fixed misspecified parameters does not learn them merely by resampling.

For state-dependent marked arrivals, an observed event contributes its pre-event intensity times its mark likelihood; a no-event gap contributes exp(−∫ Σ_m λ_m(s) ds). When intensities are exogenous and fixed, those factors cancel between particles representing x but not necessarily between particles representing excitation regimes. Use log weights and report effective sample size before systematic resampling.

## 3. Control

Use identical model inputs, information and feasible actions when comparing nominal and intensity-aware controllers. For a forward unconditional-on-future-events forecast conditional on present history, let z̄_ml(s) = E[Z_ml(t+s) | F_t]. Its components solve z̄′_ml = −β_ml z̄_ml + α_ml(μ_l + Σ_j z̄_lj), initialized at the current excitation (or its posterior mean). This differs from simply decaying the state with no future arrivals.

- **Finance:** start with one-dimensional simulated inventory, a hard inventory cap and bounded execution rate. Derive the finite-horizon HJB with terminal penalty and feasible boundary actions. The unconstrained quadratic case is the analytic check; with hard caps use an independently refined constrained dynamic-programming/HJB reference unless an explicit solution is proved. If adding stochastic fills, enforce cap feasibility at jump destinations by modeling side-dependent admissible quotes, fill rejection or another stated mechanism. Do not claim one generic closed form for Avellaneda–Stoikov and quadratic execution.
- **Robotics:** use the same QP interface on a benign damped rotary plant with bounded actuator torque and bursty external disturbances. Simulate only; no weapon, targeting, or deployment use. Compare nominal versus intensity-aware costs and prediction under matched disturbance draws.
- **QP:** keep expected excitation terms exogenous to the optimization where necessary to preserve convexity. Check feasibility and KKT residuals against a reference before attempting fast native execution. Explicitly report failure and safe fallback behavior.

## References

- [Hawkes (1971), spectra of self-exciting and mutually exciting point processes](https://doi.org/10.1093/biomet/58.1.83).
- [Ogata (1981), thinning for point-process simulation](https://doi.org/10.1109/TIT.1981.1056305).
- [Van Loan (1978), integrals involving the matrix exponential](https://ieeexplore.ieee.org/document/1101743).
- [Boyd et al. (2011), splitting methods for constrained convex optimization](https://web.stanford.edu/~boyd/papers/admm_distr_stats.html).
