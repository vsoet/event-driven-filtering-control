# Flagship extension verification

- Recorded market: 7 dedicated checks; the registered replay was byte-identical after a fresh official sample download. Neither data rows nor the publisher ZIP are in the repository.
- Recorded sensors: 6 dedicated checks; both windows reproduced the same aggregate JSON, and the native and reference posterior agreement is recorded in the summary. The bursty packet-selection schedule is synthetic; the input measurements and timestamps are recorded.
- Paired stress: 6 dedicated checks; complete numerical metrics and all 4,000 paired rows reproduced byte-for-byte. The independently scoped HJB slice is not a closed-form solution of the full stochastic constrained problem.
- Native: 2 CTest executables and 3 new cross-language tests. The frozen audit retains all 900,000 pure-C++ replay timings and 900,000 matched binding calls in aggregate order statistics. The 15 µs strict deadline target was not met; do not discard the tails as scheduler artifacts.
- Playground: 24 deterministic engine scenarios checked, covering both application settings and extreme slider values. The simulator is a scalar teaching model, not the C++ benchmark, recorded data replay, or a trade calculator.

The integrated Python suite passed all 53 tests with native bindings available on Linux. Timings are not byte-reproducible. See `results/FLAGSHIP_ARTIFACTS.sha256` for publication integrity.
