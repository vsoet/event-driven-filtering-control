# Allocations and timing: paired C++ hot-loop audit

**The strict 15 µs target was not met.** All nine sizes had measured pure C++ event-to-action calls over 15 µs. The timing includes compute but not external I/O, application scheduling, or matrix and factorization preparation. The main bottleneck was the dense ADMM QP, not state filtering.

100,000 measured events per size and execution path, plus 2,000 warm-ups. Pure C++ components were timed in a separate replay from the unnested whole event. The matching pybind run calls the same kernel once per event and returns action, iterations, and success. It includes the wrapper and Python loop's per-call timing context; its difference from C++ is not a measurement of isolated binding overhead. All measured samples are retained.

CPU: INTEL(R) XEON(R) PLATINUM 8573C, Linux, logical CPU pinned to 8 without isolation; Eigen 3.4.0, C++17, GCC 14.2.0, Python 3.12.16. Framework and workload details: [native audit guide](../../cpp/tools/README.md). Machine-readable samples summary: [audit.json](audit.json).

## Unnested event-to-action

Latencies are in µs and written **p50 / p95 / p99 / maximum**.

| State / horizon | Pure C++ | Pure calls >15 µs | Matched pybind | pybind calls >15 µs |
| --- | ---: | ---: | ---: | ---: |
| 2 / 10 | 5.722 / 6.889 / 24.876 / 4312.504 | 1,408 | 5.938 / 7.187 / 26.582 / 1194.120 | 1,507 |
| 2 / 20 | 11.727 / 14.539 / 57.911 / 1292.445 | 4,106 | 12.008 / 14.738 / 55.235 / 2540.561 | 4,788 |
| 2 / 40 | 25.797 / 44.161 / 96.778 / 5613.746 | 99,996 | 26.106 / 45.552 / 97.883 / 3062.324 | 99,997 |
| 4 / 10 | 5.674 / 6.875 / 23.347 / 569.582 | 1,367 | 5.963 / 7.194 / 27.851 / 4667.276 | 1,553 |
| 4 / 20 | 11.692 / 14.398 / 54.048 / 1628.098 | 3,559 | 12.006 / 14.727 / 55.603 / 2567.921 | 4,608 |
| 4 / 40 | 25.655 / 44.695 / 96.370 / 2832.897 | 99,995 | 25.961 / 45.349 / 97.838 / 10801.261 | 99,996 |
| 8 / 10 | 5.775 / 6.904 / 25.200 / 551.396 | 1,338 | 6.113 / 7.356 / 27.848 / 1931.160 | 1,443 |
| 8 / 20 | 11.857 / 14.697 / 53.758 / 2146.772 | 4,627 | 12.128 / 14.907 / 61.153 / 6504.564 | 4,891 |
| 8 / 40 | 25.694 / 43.858 / 92.438 / 1611.572 | 99,989 | 26.120 / 45.351 / 96.273 / 6763.887 | 99,993 |

## Component phases and QP convergence

Component latency units and percentile order are as above. Calm and jump iteration columns show **p50 / p95 / p99 / max**. Jump labels were generated independently of solver behavior; each case includes 957 impulse-labeled events and 99,043 other events. Most labeled events did not hit an active QP bound, so this is not an active-set thrashing stress test.

| State / horizon | Filter + excitation replay | Gradient + warm QP | Calm iterations | Jump iterations | QP bound active, calm / jump |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 / 10 | 0.131 / 0.240 / 0.293 / 390.498 | 5.524 / 6.759 / 25.625 / 911.082 | 21 / 25 / 27 / 33 | 22 / 25 / 26.44 / 27 | 3,101 / 9 |
| 2 / 20 | 0.144 / 0.254 / 0.361 / 1916.891 | 11.526 / 14.267 / 54.516 / 3651.276 | 21 / 25 / 27 / 36 | 22 / 25 / 27 / 27 | 3,119 / 9 |
| 2 / 40 | 0.160 / 0.270 / 0.402 / 12197.321 | 25.537 / 42.686 / 95.923 / 6763.243 | 21 / 25 / 27 / 36 | 22 / 25 / 27 / 27 | 3,121 / 9 |
| 4 / 10 | 0.165 / 0.270 / 0.365 / 253.526 | 5.511 / 6.579 / 23.375 / 909.283 | 21 / 25 / 27 / 34 | 22 / 25 / 26 / 27 | 2,625 / 6 |
| 4 / 20 | 0.179 / 0.311 / 0.462 / 131.551 | 11.520 / 14.305 / 57.498 / 2366.954 | 21 / 25 / 27 / 39 | 22 / 25 / 26 / 27 | 2,669 / 7 |
| 4 / 40 | 0.189 / 0.324 / 0.508 / 483.661 | 25.291 / 42.714 / 93.584 / 4671.098 | 21 / 25 / 27 / 39 | 22 / 25 / 26 / 27 | 2,675 / 7 |
| 8 / 10 | 0.273 / 0.379 / 0.493 / 321.915 | 5.518 / 6.582 / 24.616 / 6461.387 | 21 / 25 / 27 / 35 | 22 / 25 / 26 / 27 | 2,533 / 5 |
| 8 / 20 | 0.285 / 0.418 / 0.555 / 603.567 | 11.521 / 14.226 / 52.965 / 2449.386 | 21 / 25 / 27 / 40 | 22 / 25 / 26 / 27 | 2,591 / 7 |
| 8 / 40 | 0.293 / 0.471 / 0.713 / 558.861 | 25.287 / 42.689 / 91.523 / 2421.143 | 21 / 25 / 27 / 40 | 22 / 25 / 26 / 27 | 2,610 / 7 |

The numerical gate passed: no failed solves or applied-bound violations in 900,000 timed pure C++ actions, identical aggregate action and iteration checksums between pure C++ and pybind, and independent direct Joseph and L-BFGS-B checks before timing. Maximum errors across dimensions were 2.22e-16 in covariance, 8.15e-07 in the bounded control vector, and 8.15e-07 in its first action. The pure C++ phase and full loops kept Eigen's runtime heap-allocation guard active, with assertions enabled in Release. The guard does not cover non-Eigen allocations globally or constitute a hard real-time guarantee.

The data do not support a 1–3 iteration calm-band or a 12–18 iteration jump-band: warm-start ADMM medians were 21 calm and 22 jump. Both the longer horizons and the observed latency tails matter more than the fastest sub-15 µs median.
