# Event-Driven Filtering & Constrained Optimal Control under Point-Process Arrivals

Can using the *timing* of bursty observations improve state estimation and constrained decisions, rather than just updating on a clock?

This project will build one continuous-time simulation and estimation engine, then test the same control interface on simulated execution/inventory and benign robotics disturbance rejection. **Status: project scaffold and research protocol. No implemented estimators, solvers, or benchmark results yet.**

- [Mathematical model](docs/mathematical_model.md)
- [Evaluation protocol](docs/benchmark_protocol.md)
- [Milestones and repository layout](docs/roadmap.md)
- [Draft project summary](website/index.html)

**First implementation milestone:** a reproducible two-channel Hawkes simulator and exact linear-Gaussian event-to-event reference in Python, with analytic tests before starting C++17/Eigen.

Synthetic research only. No live order routing, market-performance claims, hardware deployment, or real-time guarantees.
