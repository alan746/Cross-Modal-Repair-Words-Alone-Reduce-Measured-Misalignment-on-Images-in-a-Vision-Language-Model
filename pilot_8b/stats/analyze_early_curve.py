"""03_early_curve: EM by optimizer step for Ctl-unrel, R-txt and R-img, and the paired differences.

Rule (generalization/README.md): write "repairs faster" only if at step 25 or 50 the
95% interval of (R-txt or R-img) - Ctl-unrel excludes 0 in the same direction for at least 2 of the 3
adapters. `curve` decides per adapter; `curve_conclusion` combines the adapters.
"""
from __future__ import annotations

import json
from pathlib import Path

from .generalization_common import dev_rates, interval, plot, write_cells, write_csv

FASTER_STEPS = (25, 50)


def curve(adapter, m0, m1, cells, out):
    """cells: {"<group>/step-<n>": dir}. Differences vs Ctl-unrel per step, paired by question."""
    rates = dev_rates({"M0": m0, "M1": m1, **cells})
    steps = sorted({int(k.split("step-")[1]) for k in cells})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_cells(out / "cells.csv", rates)
    diffs, direction = [], {}
    for step in steps:
        base = rates.get(f"Ctl-unrel/step-{step}")
        for group in ("R-txt", "R-img"):
            own = rates.get(f"{group}/step-{step}")
            if base is None or own is None:
                continue
            ci = interval(own["em"] - base["em"])
            diffs.append([step, f"{group} - Ctl-unrel", *ci])
            if step in FASTER_STEPS and ci[1] is not None:
                direction[f"{group}/step-{step}"] = ("faster" if ci[2] < 0 else "slower" if ci[1] > 0
                                                     else "no_difference")
    write_csv(out / "differences.csv", ("step", "contrast", "estimate", "lo95", "hi95"), diffs)
    decisions = {"adapter": adapter, "steps": steps, "direction_at_25_50": direction,
                 "all_zero_at_step_5": all(float(rates[k]["em"][0]) == 0 for k in rates if k.endswith("/step-5")),
                 "rule": "combine adapters with curve_conclusion(); 'faster' needs 2 of 3 adapters"}
    (out / "decisions.json").write_text(json.dumps(decisions, indent=2) + "\n")
    lines = {g: [(0, float(rates["M1"]["em"][0]))] + [(s, float(rates[f"{g}/step-{s}"]["em"][0]))
                                                      for s in steps if f"{g}/step-{s}" in rates]
             for g in ("Ctl-unrel", "R-txt", "R-img")}
    plot(out / "curve.png", f"{adapter}: early repair curve", lines,
         {"M0": (float(rates["M0"]["em"][0]), ":"), "M1": (float(rates["M1"]["em"][0]), "--")})
    return decisions


def curve_conclusion(decisions):
    """Combine per-adapter curve decisions (list of decisions.json) with 03's 2-of-3 rule."""
    verdicts = {}
    for group in ("R-txt", "R-img"):
        for step in FASTER_STEPS:
            seen = [d["direction_at_25_50"].get(f"{group}/step-{step}") for d in decisions]
            for direction in ("faster", "slower"):
                if sum(x == direction for x in seen) >= 2:
                    verdicts[f"{group}/step-{step}"] = direction
    return verdicts or {"all": "no speed difference observed"}
