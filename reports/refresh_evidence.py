"""Generate the report tables and web copy from the archived result summaries."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
FILTER_LABELS = {
    "poisson": "Poisson",
    "subcritical": "Subcritical",
    "near_critical": "Near critical",
    "fixed_excitation_mismatch": "Fixed mismatch",
    "unknown_regime": "Unknown regime",
}
CONTROL_LABELS = {"finance": "Inventory", "rotor": "Bench rotor"}


def load(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))


def put(path, value):
    (ROOT/path).write_text(value, encoding="utf-8", newline="\n")


def fhash(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


def main():
    ff = load("results/filter/evaluation-summary.json")
    cc = load("results/control/summary.json")
    nn = load("results/native/latency.json")
    assert ff["phase"] == "evaluation"
    assert not cc["is_pilot"]
    assert ff["config_sha256"] == fhash("configs/frozen_filter_eval.json")
    assert cc["config_sha256"] == fhash("configs/frozen_control_eval.json")
    assert set(ff["cases"]) == set(FILTER_LABELS)
    frows = []
    for key,label in FILTER_LABELS.items():
        f=ff["cases"][key]
        assert f["trials"] == 1000 and f["completed"] == f["trials"] - f["failures"]
        frows.append(dict(label=label,kf=f["kf_state_rmse_mean"],pf=f["pf_state_rmse_mean"],
                          count=f["completed"],trials=f["trials"],
                          kf_cov=f["kf_coverage_mean"],pf_cov=f["pf_coverage_mean"],
                          paired=f["pf_minus_kf_state_rmse"]))
    crows = []
    for key,label in CONTROL_LABELS.items():
        c=cc["comparison"][key]
        assert c["pairs"] == 64 and c["paired_95_ci"][0] <= c["mean_aware_minus_nominal"] <= c["paired_95_ci"][1]
        crows.append(dict(label=label,nominal=c["nominal_mean"],aware=c["aware_mean"],
                          delta=c["mean_aware_minus_nominal"],ci=c["paired_95_ci"],
                          fallbacks=c["fallbacks"],violations=c["constraint_violations"]))
    n=nn["warm"]["event_to_action"]; early=nn["cold_first_event_to_action"]
    for who in ("python","native"):
        assert n[who]["calls"] == nn["cases"]*nn["repeats"]
        assert n[who]["p50_us"] <= n[who]["p95_us"] <= n[who]["p99_us"] <= n[who]["max_us"]
    assert n["max_abs_parity_error"] < 1e-8
    put("reports/display.json",json.dumps(dict(filter=frows,control=crows,native=n),indent=2)+"\n")

    def tc(name,value):
        return "\\newcommand{\\"+name+"}{"+value+"}\n"

    def row(cells):
        return " & ".join(map(str,cells))+r" \\"+"\n"

    unknown=frows[-1]
    known_counts=sum(x["trials"] for x in frows)
    successes=sum(x["count"] for x in frows)
    summary=(f"The paired filter study scored {successes:,} of {known_counts:,} predeclared trials. "
             f"In the unknown-regime case, the mean per-trial state RMSE was "
             f"{unknown['kf']:.4f} for the fixed-model Kalman baseline and {unknown['pf']:.4f} for the particle filter. "
             "The point estimates favored intensity-aware MPC in both 64-pair studies, but neither paired interval excluded zero. "
             f"The native event-to-action replay had a {n['native']['p50_us']:.1f} microsecond median "
             f"({n['python']['p50_us']:.1f} for the Python reference), for the audited small problem only.")
    fs=(r"\begin{center}\begin{tabular}{lrrrr}\toprule" +"\n"
        +row(["Arrival model","Completed","Kalman RMSE","PF RMSE","PF minus Kalman"]) + "\\midrule\n"
        + "".join(row([f["label"],f["count"],f'{f["kf"]:.4f}',f'{f["pf"]:.4f}',f'{f["paired"]["mean"]:+.4f}']) for f in frows)
        +r"\bottomrule\end{tabular}\end{center}"+"\n")
    uf=ff["cases"]["unknown_regime"]
    gap=uf["exact_minus_mark_only_state_rmse"]
    fs+=(f"On the unknown-regime cohort the exact finite-mixture check had RMSE "
         f"{uf['exact_state_rmse_mean']:.4f} with timestamps and {uf['mark_only_state_rmse_mean']:.4f} "
         f"with mark likelihood alone. The paired timestamp-minus-mark-only difference was "
         f"{gap['mean']:+.4f} (95\\% interval [{gap['ci95'][0]:+.4f}, {gap['ci95'][1]:+.4f}]).")
    cs=(r"\begin{center}\begin{tabular}{lrrrr}\toprule" +"\n"
        +row(["Track","Nominal","Intensity-aware","Paired difference","95\\% paired interval"]) + "\\midrule\n"
        + "".join(row([c["label"],f'{c["nominal"]:.4f}',f'{c["aware"]:.4f}',f'{c["delta"]:+.4f}',
                      f'[{c["ci"][0]:+.4f}, {c["ci"][1]:+.4f}]']) for c in crows)
        +r"\bottomrule\end{tabular}\end{center}"+"\n")
    ref=cc["reference"]["constrained_same_forecast"]
    cs+=(f"The deterministic constrained comparison had a final DP-to-ADMM value gap of {ref['absolute_dp_gap']:.2g} in cost units. "
         f"Across both stochastic cohorts: {sum(c['violations'] for c in crows)} reported limit violations, "
         f"{sum(c['fallbacks'] for c in crows)} fallback actions. Costs across tracks are not on the same scale.")
    ns=(r"\begin{center}\begin{tabular}{lrrrrr}\toprule" +"\n"
        +row(["Implementation","p50","p95","p99","Maximum","$>1$ ms"]) + "\\midrule\n")
    for who in ("python","native"):
        d=n[who]
        ns+=row([who.title(),*(f'{d[k]:.1f}' for k in ("p50_us","p95_us","p99_us","max_us")),d["calls_above_1ms"]])
    ns+=r"\bottomrule\end{tabular}\end{center}"+"\n"
    ns+=(f"All latency columns except the last are in microseconds; {n['native']['calls']} warm calls per method. "
         f"The first-event timing median was {early['native']['p50_us']:.1f} for native and "
         f"{early['python']['p50_us']:.1f} for Python (microseconds). "
         "This audit combines the scoped transition, arrival, filtering and QP primitives; it is not a deployment benchmark.")
    rs=(r"From the repository root, follow \texttt{docs/reproduction.md} to install dependencies, "
        r"run the independent tests, and reproduce the experiments. The release stores frozen input configs, "
        r"summary JSON and proof-of-replay hashes. Timings must be remeasured, not treated as byte-reproducible. "
        r"Use \texttt{python reports/refresh\_evidence.py} to regenerate this report's tables from the archived JSON.")
    macros = ("EvidenceOverview","EvidenceFilter","EvidenceControl","EvidenceNative","EvidenceReplay")
    put("reports/evidence.tex","% Generated by reports/refresh_evidence.py. Do not edit.\n"+
        "".join(tc(k,v) for k,v in zip(macros,(summary,fs,cs,ns,rs))))
    website=(ROOT/"reports/site_template.html").read_text(encoding="utf-8")
    filters="\n".join(f'<tr><th scope="row">{f["label"]}</th><td>{f["kf"]:.4f}</td><td>{f["pf"]:.4f}</td><td>{f["count"]:,} / 1,000</td></tr>' for f in frows)
    controls="\n".join(f'<tr><th scope="row">{c["label"]}</th><td>{c["nominal"]:.4f}</td><td>{c["aware"]:.4f}</td><td>{c["delta"]:+.4f} [{c["ci"][0]:+.4f}, {c["ci"][1]:+.4f}]</td></tr>' for c in crows)
    for key,value in {"@SUMMARY@":summary,"@NATIVE_MEDIAN@":f"{n['native']['p50_us']:.1f}",
        "@NATIVE_P99@":f"{n['native']['p99_us']:.1f}","@NATIVE_MAX@":f"{n['native']['max_us']:.1f}",
        "@NATIVE_MISSES@":str(n["native"]["calls_above_1ms"]),"@NATIVE_CALLS@":str(n["native"]["calls"]),
        "@FILTER_ROWS@":filters,"@CONTROL_ROWS@":controls}.items():
        assert website.count(key)==1
        website=website.replace(key,value)
    put("website/index.html",website)


if __name__ == "__main__":
    main()
