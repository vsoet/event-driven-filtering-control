# Native research kernels

Optional C++17/Eigen 3.4/pybind11 backend for the reference experiment. It covers two-channel Hawkes recursion, thinning and mean forecasting; a two-state, scalar-input, scalar-observation event Kalman step and exact discretization; finite-mode PF transition, marked and unmarked timing weights, marginal moments, mode mass, ESS and systematic selection; and a dense linear-constraint ADMM QP. The bounded-state particle step consumes caller-provided process/jump draws and per-mode Hawkes log increments and returns full states, log weights, normalized weights, ESS, marginal moments, and mode masses. The full hidden-regime benchmark still orchestrates events, random draws and policy in Python. Native thinning uses a different seed stream from NumPy; deterministic recursions and distributional checks, not sample equality, validate that part.

Input arrays are borrowed as aligned, C-contiguous float64 maps without implicit NumPy conversion. Read-only inputs are accepted. Fixed-size expressions can make small stack copies; outputs are new Python-owned arrays. The Eigen runtime heap guard is active around the fixed-size Kalman and Hawkes arrival kernels, including on Release builds. This does **not** imply zero allocations by the binding, matrix-exponential implementation, dynamic QP factorization, simulator output, or entire process.

## Linux build and verification

From repo root, use the Python project environment (NumPy/SciPy required). Consumer environments also need a C++17 compiler and Eigen 3.4 headers.

```sh
python -m pip install pybind11==2.13.6 cmake==3.31.6
cmake -S cpp -B build/native -DCMAKE_BUILD_TYPE=Release \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/native -j2
ctest --test-dir build/native --output-on-failure
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=python:build/native \
  python -m unittest discover -s tests -p test_native_bindings.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=python:build/native \
  python -m edfc.experiments.latency_audit --out results/native/latency.json
```

If Eigen is vendored rather than installed as a CMake package, add `-DEDFC_EIGEN_INCLUDE=/path/to/eigen3` at configure time. A Windows multi-configuration generator also needs `--config Release` for build, `-C Release` for CTest and the module's actual (often `build/native/Release`) directory in the semicolon-separated PYTHONPATH. This audit was verified on Linux, not on Windows.

## Interpretation

The standalone end-to-end microbenchmark starts with an already delivered synthetic event and calls exact transition, event Kalman update, Hawkes likelihood/recursion, identical Python QP assembly, and native or Python ADMM. It ends with an action and excludes data transport, scheduling, plant operation and the asynchronous PF driver. Calls include output array construction and the Python binding; only fresh first calls exclude module import/initialization. All latency numbers are observational on the tested cloud CPU. The recorded 1 ms exceedance counts are a reporting threshold, not a predeclared performance or safety requirement.
