# Release verification

- Python: **31 tests passed** with the native extension available, including the 17 reference/filter checks, the control tests, and cross-language native comparisons.
- CTest: **1/1 passed**; tests cover independent thin/simulation and expected-intensity checks, filter/discretization and finite-mode particle updates, and constrained QP convergence/failure reporting.
- Filtering: all **5,000** evaluation trials completed. Both pilot and held-out numerical summaries and trial CSVs replayed byte for byte on the audited Linux environment.
- Control: both **64-pair** comparisons completed, with the summary and all **256** policy-trial rows reproducing byte for byte.
- Native timings are observations, not deterministic expected artifacts. See the latency JSON for scope, cold and warm timing tails, workload dimensions and parity error.
- The pure-Python wheel was built and installed into a disposable directory, then its Hawkes, propagation and QP imports were verified.
- Two SVGs and the 6-page technical note were generated from the archived statistics. Source for both is included.

Use `sha256sum -c results/ARTIFACTS.sha256` from the repository root to verify the published archives. The decompressed filter CSV hashes are also documented in the filter study report.
