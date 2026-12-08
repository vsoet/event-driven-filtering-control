"""Paired Hawkes filtering, including a finite-mode conditioning oracle."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import time as clock

import numpy as np

from edfc import linear
from edfc.hawkes import Hawkes
from edfc.particle import moments, normalize, systematic_resample


def laws(cfg, case):
    """Return true candidate laws, filtering laws, and physical jump regime set."""
    def build(name):
        p = cfg["case_parameters"][name]
        beta = np.asarray(cfg["model"]["beta"])
        return Hawkes(p["mu"], np.asarray(p["K"]) * beta, beta)

    if case == "unknown_regime":
        bank = (build("subcritical"), build("alternative"))
        return bank, bank
    if case == "fixed_excitation_mismatch":
        # Physical parameters are unchanged. Excitation is pinned incorrectly.
        return (build("near_critical"),), (build("subcritical"),)
    return (build(case),), (build(case),)


def syst(cfg):
    return {k: np.asarray(v, dtype=float) for k, v in cfg["model"].items()}


def transition(p, dt):
    """Diagonal OU closed form for this fixed study; tested against Van Loan."""
    a = p["drift"]
    phi = np.exp(a * dt)
    kick = p["constant_input_drift"] * np.expm1(a * dt) / a
    q = p["brownian_sigma"] ** 2 * np.expm1(2 * a * dt) / (2 * a)
    return phi, kick, q


def trajectory(cfg, case, seed):
    true_bank, bank = laws(cfg, case)
    # Named independent stream positions: hidden regime, arrivals, initial state,
    # Brownian motion, physical jumps, observation noise, and filter sampling.
    mode_rng, arrivals, prior, diffusion, jumps, noise, infer = [
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(7)
    ]
    mode = int(mode_rng.integers(len(true_bank)))
    p = syst(cfg)
    horizon = cfg["horizon_seconds"]
    grid = np.arange(cfg["scoring_interval_seconds"], horizon + 1e-12, cfg["scoring_interval_seconds"])
    event_times, channels = true_bank[mode].simulate(horizon, arrivals)
    # In exact timestamp ties at scoring times, mark first, then score posterior.
    points = sorted(list(zip(event_times, map(int, channels))) + [(t, -1) for t in grid],
                    key=lambda pair: (pair[0], pair[1] < 0))
    state = prior.normal(size=len(p["initial_std"])) * p["initial_std"]
    truth_z = np.zeros((2, 2))
    rows, last = [], 0.0
    for t, ch in points:
        dt = t - last
        phi, drift, q = transition(p, dt)
        last = t
        truth_z *= np.exp(-true_bank[mode].beta * dt)
        state = phi * state + drift + diffusion.normal(size=2) * np.sqrt(q)
        if ch >= 0:
            state += p["jump_means"][mode, ch] + jumps.normal(size=2) * p["jump_std"]
            y = float(p["measurement_rows"][ch] @ state + noise.normal() * p["measurement_std"][ch])
            truth_z[:, ch] += true_bank[mode].alpha[:, ch]
        else:
            y = None
        rows.append((t, ch, y, state.copy(), true_bank[mode].intensity(truth_z)))
    return p, bank, rows, infer, mode, len(event_times)


def trial(cfg, case, seed):
    p, bank, rows, rng, true_mode, num_events = trajectory(cfg, case, seed)
    nm = len(bank)
    n = cfg["particles"]
    mode = rng.integers(nm, size=n)
    x = rng.normal(size=(n, 2)) * p["initial_std"]
    lw = np.full(n, -np.log(n))
    w = np.full(n, 1 / n)
    logfull = np.full(nm, -np.log(nm))
    logmark = logfull.copy()
    post = np.full(nm, 1 / nm)
    mark_only = post.copy()
    mean = np.zeros((nm, 2))
    cov = np.repeat(np.diag(p["initial_std"] ** 2)[None, :, :], nm, axis=0)
    z = np.zeros((nm, 2, 2))
    mu = np.stack([h.mu for h in bank])
    alpha = np.stack([h.alpha for h in bank])
    beta = np.stack([h.beta for h in bank])
    ss = p["jump_std"] ** 2
    sq = {k: [] for k in ("kf", "pf", "exact", "mark_only")}
    cv = {k: [] for k in sq}
    intens_sq = {"kf": [], "pf": [], "exact": []}
    ess_values, nis, pf_nis = [], [], []
    resamples, last = 0, 0.
    for t, ch, y, true_state, true_intensity in rows:
        dt = t - last
        last = t
        phi, drift, q = transition(p, dt)
        mean = mean * phi + drift
        cov = cov * phi[:, None] * phi[None, :]
        cov[:, [0, 1], [0, 1]] += q
        x = x * phi + drift + rng.normal(size=(n, 2)) * np.sqrt(q)

        dec = np.exp(-beta * dt)
        hazard = dt * mu.sum(axis=1) + (z * (-np.expm1(-beta * dt)) / beta).sum(axis=(1, 2))
        z *= dec
        l_t = mu + z.sum(axis=2)
        lw -= hazard[mode]
        logfull -= hazard
        if ch >= 0:
            x += p["jump_means"][mode, ch] + rng.normal(size=(n, 2)) * p["jump_std"]
            mean += p["jump_means"][:nm, ch]
            cov[:, [0, 1], [0, 1]] += ss
            H = p["measurement_rows"][ch]
            r = p["measurement_std"][ch] ** 2

            # Predictive standardized residual for PF, weighted by the time
            # likelihood and pre-event channel intensity, but not the mark.
            logevent = np.log(l_t[:, ch])
            lw += logevent[mode]
            priorw, _ = normalize(lw)
            px = x @ H
            mu0 = priorw @ px
            v0 = priorw @ ((px - mu0)**2) + r
            pf_nis.append(float((y - mu0)**2 / v0))
            logfull += logevent

            lw -= 0.5 * (y - px) ** 2 / r  # constants same for every particle
            err = y - mean @ H
            innov = (cov @ H) @ H + r
            nis.append(float(err[0]**2 / innov[0]))
            gains = cov @ H / innov[:, None]
            mean += gains * err[:, None]
            U = np.eye(2)[None, :, :] - gains[:, :, None] * H[None, None, :]
            cov = U @ cov @ np.swapaxes(U, 1, 2) + r * gains[:, :, None] * gains[:, None, :]
            ll = -0.5 * (np.log(innov) + err ** 2 / innov)
            logmark += ll
            logfull += ll
            z[:, :, ch] += alpha[:, :, ch]

        w, ess = normalize(lw)
        post, _ = normalize(logfull)
        mark_only, _ = normalize(logmark)
        # Scores are on exogenous calendar timestamps; no future observations.
        if ch < 0:
            pmean, pvar = moments(x, w)
            emean = post @ mean
            mmean = mark_only @ mean
            diag = np.diagonal(cov, axis1=1, axis2=2)
            estimates = {
                "kf": (mean[0], diag[0]),
                "pf": (pmean, pvar),
                "exact": (emean, post @ (diag + (mean - emean)**2)),
                "mark_only": (mmean, mark_only @ (diag + (mean - mmean)**2)),
            }
            for k, (m, v) in estimates.items():
                e = true_state - m
                sq[k].append(float(np.mean(e**2)))
                cv[k].append(float(np.mean(np.abs(e) <= 1.959963984540054 * np.sqrt(v))))
            iw = np.bincount(mode, weights=w, minlength=nm)
            for k, estimate in (("kf", l_t[0]), ("pf", iw @ l_t), ("exact", post @ l_t)):
                intens_sq[k].append(float(np.mean((true_intensity - estimate)**2)))
        elif ess < cfg["ess_fraction"] * n:
            ind = systematic_resample(w, rng)
            x, mode = x[ind], mode[ind]
            lw.fill(-np.log(n))
            w.fill(1 / n)
            resamples += 1
        if ch >= 0:
            ess_values.append(ess / n)

    out = dict(seed=seed, case=case, num_events=num_events, true_mode=true_mode, resamples=resamples,
               ess=None if not ess_values else float(np.mean(ess_values)),
               kf_nis=None if not nis else float(np.mean(nis)),
               pf_nis=None if not pf_nis else float(np.mean(pf_nis)),
               correct_mode_prob_pf=float(w[mode == true_mode].sum()),
               correct_mode_prob_exact=float(post[true_mode]), correct_mode_prob_mark_only=float(mark_only[true_mode]))
    for k in sq:
        out[k + "_state_rmse"] = float(np.sqrt(np.mean(sq[k])))
        out[k + "_coverage"] = float(np.mean(cv[k]))
    for k in intens_sq:
        out[k + "_intensity_rmse"] = float(np.sqrt(np.mean(intens_sq[k])))
    return out


def summarize(trials, cases):
    result = {}
    for case in cases:
        rows = [r for r in trials if r["case"] == case]
        usable = [r for r in rows if "failure" not in r]
        item = {"trials": len(rows), "completed": len(usable), "failures": len(rows)-len(usable)}
        result[case] = item
        if not usable:
            continue
        nums = [k for k in usable[0] if k not in ("seed", "case", "true_mode")]
        for key in nums:
            observations = [r[key] for r in usable if r[key] is not None]
            if observations:
                item[key + "_mean"] = float(np.mean(observations))
        for left, right in (("pf", "kf"), ("exact", "mark_only"), ("pf", "exact")):
            delta = np.array([r[left + "_state_rmse"] - r[right + "_state_rmse"] for r in usable])
            if len(delta) >= 2:
                from scipy.stats import t
                half = float(t.ppf(.975, len(delta)-1) * delta.std(ddof=1)/np.sqrt(len(delta)))
                item[f"{left}_minus_{right}_state_rmse"] = dict(mean=float(delta.mean()),
                                                               ci95=[float(delta.mean()-half), float(delta.mean()+half)])
    return result


def main(argv=None):
    pa = ArgumentParser(description=__doc__)
    pa.add_argument("--config", type=Path, default=Path("configs/frozen_filter_eval.json"))
    pa.add_argument("--out", type=Path, default=Path("results/filter"))
    pa.add_argument("--phase", choices=["pilot", "evaluation"], required=True)
    args = pa.parse_args(argv)
    payload = args.config.read_bytes()
    cfg = json.loads(payload)
    cases = cfg["evaluation_cases"]
    trials, perf = [], {}
    count, first = cfg[f"{args.phase}_trials_per_condition"], cfg[f"{args.phase}_seed_start"]
    args.out.mkdir(parents=True, exist_ok=True)
    for j, case in enumerate(cases):
        start = clock.perf_counter()
        for seed in range(first + 10000 * j, first + 10000 * j + count):
            try:
                r = trial(cfg, case, seed)
                if not all(np.isfinite(v) for k, v in r.items() if k != "case" and v is not None):
                    raise FloatingPointError("nonfinite benchmark score")
                trials.append(r)
            except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
                trials.append(dict(seed=seed, case=case, failure=f"{type(error).__name__}: {error}"))
        perf[case] = clock.perf_counter() - start
        print(f"{case}: completed {count} attempts in {perf[case]:.3f} s", flush=True)
    schema = sorted({k for r in trials for k in r})
    with (args.out / f"{args.phase}-trials.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, schema, lineterminator="\n")
        writer.writeheader()
        writer.writerows(trials)
    result = dict(phase=args.phase, config_sha256=hashlib.sha256(payload).hexdigest(),
                  cases=summarize(trials, cases))
    (args.out / f"{args.phase}-summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.out / f"{args.phase}-timing.json").write_text(json.dumps(dict(total_simulation_and_both_filters_seconds_by_case=perf), indent=2) + "\n",
                                                     encoding="utf-8")

    return int(any("failure" in row for row in trials))


if __name__ == "__main__":
    raise SystemExit(main())
