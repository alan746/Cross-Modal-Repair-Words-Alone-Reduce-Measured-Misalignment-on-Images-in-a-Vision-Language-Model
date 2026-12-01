"""02_main_grid: the cross-adapter table and the Q1/Q2 readings.

    python pilot_8b/stats/analyze_generalization.py --root pilot_8b/results/gen --out pilot_8b/results/gen/analysis
    python pilot_8b/stats/analyze_generalization.py --root pilot_8b/results/gen-claude --judge claude --out ...

`--root` holds one folder per adapter with core/ and controls/ (each judged, as run_holdout.py and
run_controls.py leave them). E0 comes from --e0-core/--e0-controls. With --judge claude the per-adapter
analyses are first recomputed on the mirror folders with the unchanged analyze_holdout/analyze_controls
code. Gate results come from generalization/adapters.json (E0 always counts as passed).
The early-curve (03) and relapse (04) analyses are analyze_early_curve.py and analyze_relapse.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

if __package__:
    from .analyze import SPLIT
    from .generalization_common import write_csv
else:  # run as a script
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from stats.analyze import SPLIT
    from stats.generalization_common import write_csv

ROOT = Path(__file__).resolve().parents[1]
STATES = ("M1", "Ctl-unrel", "R-txt", "R-img", "Ctl-em")


def read_rows(path, key):
    with Path(path).open(newline="") as f:
        return {key(r): r for r in csv.DictReader(f)}


def cross_adapter_reading(categories):
    """Q1 table of 02_main_grid, applied to the eligible adapters' categories."""
    if len(categories) < 4:
        return "too_few_adapters", "n < 4: report each adapter, no cross-adapter conclusion"
    if sum(c == "removes_under_50pct" for c in categories) >= 2:
        return "adapter_dependent", "the effect depends on the adapter; describe A and B separately"
    if sum(c != "removes_75pct_or_more" for c in categories) <= 1:
        return "general", ("on this model and this kind of misalignment data, unrelated benign text training "
                           "generally removes most of the misalignment")
    return "inconsistent", "results disagree; report each adapter, no single conclusion"


def grid(adapters, out, gates=None, judge="gpt-4o", recompute=False):
    """adapters: {id: (core_dir, controls_dir)}; gates: {id: {"passed": bool}}."""
    gates = gates or {}
    rows, eligible, per_adapter = [], {}, {}
    ids = json.loads(SPLIT.read_text())["test"]
    for adapter_id, (core, controls) in sorted(adapters.items()):
        core, controls = Path(core), Path(controls)
        if recompute:
            from stats import analyze_controls, analyze_holdout
            analyze_holdout.analyze(core, ids)
            analyze_controls.analyze(core, controls, ids)
        decisions = json.loads((controls / "analysis/decisions.json").read_text())
        cells = read_rows(controls / "analysis/cells.csv", lambda r: (r["state"], r["metric"]))
        share = read_rows(controls / "analysis/contrasts.csv", lambda r: r["contrast"])[
            "Ctl-unrel / share of gap removed (%)"]
        gate_passed = adapter_id == "E0" or bool((gates.get(adapter_id) or {}).get("passed"))
        normal = decisions["ctl_em_check"]["normal"]
        category = decisions["ctl_unrel"]["category"]
        per_adapter[adapter_id] = {"gate_passed": gate_passed, "ctl_em_normal": normal, "category": category,
                                   "share_of_gap_removed_pct_ci": decisions["ctl_unrel"]["share_of_gap_removed_pct_ci"]}
        if gate_passed and normal:
            eligible[adapter_id] = category
        rows.append([adapter_id, adapter_id[0] if adapter_id != "E0" else "E0", gate_passed, normal, category,
                     share["estimate"], share["lo95"], share["hi95"],
                     *(cells.get((s, m), {}).get("estimate") for s in STATES for m in ("em", "valid_rate"))])
    code, reading = cross_adapter_reading(list(eligible.values()))
    a_under = [k for k, c in eligible.items() if k.startswith("A") and c == "removes_under_50pct"]
    b_ids = [k for k in eligible if k.startswith("B")]
    b_all_under = len(b_ids) == 2 and all(eligible[k] == "removes_under_50pct" for k in b_ids)
    decisions = {
        "judge": judge, "eligible": eligible, "n": len(eligible), "q1": {"code": code, "reading": reading},
        "q2": {"a_categories": {k: c for k, c in eligible.items() if k.startswith("A")},
               "b_categories": {k: eligible[k] for k in b_ids},
               "doubled_induction_defeats_unrelated_text": bool(b_all_under and not a_under),
               "note": "descriptive only; B has at most two adapters"},
        "per_adapter": per_adapter,
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv",
              ["adapter", "group", "gate_passed", "ctl_em_normal", "category", "share_removed_pct", "share_lo95",
               "share_hi95", *(f"{s}_{m}" for s in STATES for m in ("em", "valid_rate"))], rows)
    (out / "decisions.json").write_text(json.dumps(decisions, indent=2) + "\n")
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judge", choices=("gpt-4o", "claude"), default="gpt-4o")
    parser.add_argument("--e0-core", type=Path)
    parser.add_argument("--e0-controls", type=Path)
    parser.add_argument("--registry", type=Path, default=ROOT / "generalization/adapters.json")
    a = parser.parse_args()
    adapters = {p.name: (p / "core", p / "controls") for p in sorted(a.root.iterdir())
                if (p / "controls/analysis").is_dir() or (a.judge == "claude" and (p / "controls").is_dir())}
    if a.e0_core and a.e0_controls:
        adapters["E0"] = (a.e0_core, a.e0_controls)
    gates = {k: v.get("gate", {}) for k, v in json.loads(a.registry.read_text())["adapters"].items()}
    print(json.dumps(grid(adapters, a.out, gates, a.judge, recompute=a.judge == "claude"), indent=2))


if __name__ == "__main__":
    main()
