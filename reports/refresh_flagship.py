"""Build the extended GitHub Pages summary from the four archived studies."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def row(label, *cells):
    return '<tr><th scope="row">' + label + "</th>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"


def main():
    market = load("results/recorded_market/summary.json")
    sensor = load("results/recorded_sensor/summary.json")
    stress = load("results/stress/summary.json")
    native = load("results/hotloop/audit.json")
    assert not stress["pilot"] and len(native["combinations"]) == 9
    market_rows = []
    labels = {"event_particle": "Native event PF", "fixed_clock_kalman": "Fixed-clock Kalman", "persistence": "Last quote (persistence)"}
    for method,label in labels.items():
        a = market["scored"][method]
        cost = market["balanced_mandatory_unwind"][method]["inventory_penalized_cost_usd"]
        market_rows.append(row(label, f"{a['price_mae_ticks']:.3f}", f"{a['spread_mae_ticks']:.3f}", f"{cost:.4f}"))
    sensor_rows = []
    for w in sensor["windows"]:
        a,p = (w["methods"][s] for s in ("adaptive","periodic_equal_count"))
        k = a["schedule"]["pose_packets_excluding_initialization"]
        assert p["schedule"]["pose_packets_excluding_initialization"] == k
        sensor_rows.append(row("Held-out" if w["role"]=="heldout" else w["role"].title(), k, f"{p['overall']['rmse_deg']:.4f}",f"{a['overall']['rmse_deg']:.4f}"))
    stress_rows=[]
    violations=fallbacks=0
    for r in ("calm","clustered"):
        for track,label in (("finance","Inventory"),("rotor","Bench rotor")):
            s=stress["regimes"][r][track]
            assert s["pairs"] == 1000
            violations+=sum(s["violations"])
            fallbacks+=sum(s["fallbacks"])
            loss = s["loss"]
            c = s["upper_99_cvar"]
            lo, hi = loss["paired_95_ci"]
            stress_rows.append(row(r.title()+" / "+label, f"{loss['nominal_mean']:.4f} → {loss['aware_mean']:.4f}",
                                   f"{loss['difference_aware_minus_nominal']:+.4f} [{lo:+.4f}, {hi:+.4f}]",
                                   f"{loss['two_sided_p']:.2e}",f"{c['nominal']:.4f} → {c['aware']:.4f}"))
    cf=stress["regimes"]["clustered"]["finance"]["path_drawdown"]
    cr=stress["regimes"]["clustered"]["rotor"]["path_drawdown"]
    stress_note=(f"Clustered mean costs fell in both synthetic tracks, but finance CVaR rose. "
                 f"Worst observed drawdown rose from {cf['max_nominal']:.3f} to {cf['max_aware']:.3f} "
                 f"in finance and from {cr['max_nominal']:.3f} to {cr['max_aware']:.3f} on the rotor. "
                 f"Across all 240,000 actions: {violations} hard-limit violations; {fallbacks} fallbacks.")
    native_rows=[]
    for c in native["combinations"]:
        q=c["event_to_action"]
        assert q["count"]==100000
        assert q["p50_us"] <= q["p99_us"] <= q["max_us"]
        native_rows.append(row(f"{c['state_dimension']} × {c['horizon']}",
             f"{c['filter']['p50_us']:.2f}", f"{c['qp']['p50_us']:.2f}",
             f"{q['p50_us']:.2f}", f"{q['p99_us']:.2f}", f"{q['max_us']:.2f}",
             f"{c['pybind_event_to_action']['p50_us']:.2f}", f"{q['over_15us']:,}",
             f"{c['calm_iterations']['p50']:g} / {c['jump_iterations']['p50']:g}"))
    meds=[c["event_to_action"]["p50_us"] for c in native["combinations"]]
    late=sum(c["event_to_action"]["over_15us"] for c in native["combinations"])
    p=sensor["windows"][-1]["methods"]
    replacements={
        "PRICE_CARD":f"{market['scored']['event_particle']['price_mae_ticks']:.3f} vs {market['scored']['fixed_clock_kalman']['price_mae_ticks']:.3f}",
        "MARKET_COUNT":f"{market['test']['paired_scored_rows']:,}",
        "SENSOR_CARD":f"{p['periodic_equal_count']['overall']['rmse_deg']:.4f}° → {p['adaptive']['overall']['rmse_deg']:.4f}°",
        "NATIVE_CARD":f"{min(meds):.2f}–{max(meds):.2f} µs",
        "MARKET_ROWS":"\n".join(market_rows),"SENSOR_ROWS":"\n".join(sensor_rows),
        "STRESS_ROWS":"\n".join(stress_rows),"STRESS_NOTE":stress_note,
        "NATIVE_ROWS":"\n".join(native_rows),
        "NATIVE_NOTE":f"{late:,} of 900,000 core events exceeded 15 µs. " +
          ("The deterministic sub-15 µs target was not met. " if late else "No exceedance was observed; this is not proof of a hard deadline. ") +
          "Wall-clock latency and iterations describe this ADMM configuration on this host; they are not deployment guarantees.",
    }
    page=(ROOT/"reports/flagship_template.html").read_text(encoding="utf-8")
    for key,value in replacements.items():
        marker=f"@{key}@"
        assert page.count(marker)==1,key
        page=page.replace(marker,value)
    (ROOT/"website/flagship/index.html").write_text(page, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
