# Reproduce and audit

Run from the repository root. The reference evidence used Linux, CPython 3.12, NumPy 2.3.5, and SciPy 1.17.0. The pinned Python dependencies are in `requirements-lock.txt`; use a new virtual environment.

```sh
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m edfc.experiments.paired_filter_benchmark --phase pilot --out build/repro/filter
python -m edfc.experiments.paired_filter_benchmark --phase evaluation --out build/repro/filter
python -m edfc.experiments.control_regret_study --out build/repro/control
```

In PowerShell, set the environment variables as `$env:OPENBLAS_NUM_THREADS = '1'` (and likewise for OMP and MKL); the Python commands are the same. Timing on Windows is not validated as equivalent to Linux.

The statistical summaries and full trial rows are archived in `results/`; the filter trial CSVs are gzip-compressed. See [filter report](../results/filter/REPORT.md) for the raw CSV digests, scoring convention, four estimator definitions and timing ablation. Replayed statistics should agree numerically across compatible platforms; floating-point differences between library builds can change byte hashes. Timings are observational and are never compared byte for byte. Inspect failure counts before comparing metrics.

For the optional native extension, follow [C++ build and test commands](../cpp/README.md). Build out of tree; no platform binaries are committed. With the built module available in Python, rerun the entire test suite, including native parity of actual condensed inventory and rotor QPs. The separate [latency audit](../results/native/latency.json) intentionally measures a fixed small event-to-action path, not the end-to-end particle filter or a hardware loop.

Refresh the paper and static executive site from the **archived** benchmark summaries, not from pilot results:

```sh
python reports/refresh_evidence.py
python -m edfc.plots.render_figures
(cd reports && tectonic working_paper.tex)
python -m http.server 8000 --directory website
```

The report is six pages, and the web page includes accessible HTML tables with the plotted values. The final site can be published directly from the contents of `website/` on a dedicated Pages branch. The Python package is research code, not a trading or deployment service.
