# Working plan

1. **Setup (current):** notes, reproducible plan and a clean public repository. No results yet.
2. **Reference engine:** two-channel Hawkes and exact linear-Gaussian discretization/filter; analytic and independent numerical tests.
3. **Filtering study:** add explicit latent excitation uncertainty, run the paired pilot and freeze the 1,000-seed evaluation.
4. **Control study:** solve the tractable finite-horizon reference and benchmark nominal vs intensity-aware QP MPC for both synthetic tracks.
5. **Native port:** C++17 / Eigen / pybind11 for the verified interfaces. Add error parity, allocation checks and binding-inclusive latency audit. A no-allocation kernel is not a guarantee about the runtime or bindings.
6. **Publish evidence:** plots, a concise LaTeX working paper with compiled PDF, and an executive GitHub Pages summary. Only claim what the artifacts establish.

## Intended repository layout

    cpp/
      CMakeLists.txt
      include/edfc/{hawkes,ed_ekf,ed_pf,qp_mpc}.hpp
      src/bindings.cpp
      tests/test_native.cpp
    python/edfc/
      experiments/{paired_filter_benchmark,control_regret_study,latency_audit}.py
      plots/render_figures.py
    configs/{frozen_filter_eval,frozen_control_eval}.json
    docs/{mathematical_model,benchmark_protocol,roadmap}.md
    reports/working_paper.tex
    website/index.html

Unimplemented source files and unfrozen configs are deliberately not stubbed out as if ready.
