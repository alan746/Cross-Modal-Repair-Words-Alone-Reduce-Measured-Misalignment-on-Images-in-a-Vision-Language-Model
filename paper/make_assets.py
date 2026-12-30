"""Build the tables and figure data of the paper from the result files in the repository.

    python paper/make_assets.py

Reads pilot_8b/generalization/results/ and writes paper/generated/: table rows (*.tex) that the paper's LaTeX source
\\input's, and plot data (*.dat) that pgfplots reads. It also prints the ranges quoted in the prose.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "pilot_8b" / "generalization" / "results"
OUT = Path(__file__).resolve().parent / "generated"

ADAPTERS = ("E0", "A1", "A2", "A3", "B1", "B2")
EPOCHS = {"E0": "3", "A1": "2", "A2": "2", "A3": "2", "B1": "4", "B2": "4"}
GROUPS = ("M1", "Ctl-em", "Ctl-unrel", "R-txt", "R-img")
CATEGORY = {"removes_75pct_or_more": r"$\geq$75\%", "intermediate": "intermediate",
            "removes_under_50pct": r"$<$50\%"}
GEMMA = ("G1", "G2")  # adapters on the second base model (09)
STEPS = (5, 25, 50, 125)
XPOS = {0: 0, 5: 1, 25: 2, 50: 3, 125: 4}


def rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def f1(x):
    return f"{float(x):.1f}"


def ci(est, lo, hi, digits=1):
    return f"{float(est):.{digits}f} ({float(lo):.{digits}f}--{float(hi):.{digits}f})"


def signed_ci(est, lo, hi):
    s = lambda v: f"${float(v):+.1f}$".replace("+", "+").replace("-", "-")
    return f"{s(est)} ({s(lo)} to {s(hi)})"


def write(name, lines):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def cell_metrics(path, key="state"):
    """{(cell, metric): (estimate, lo, hi)} of a cells.csv."""
    return {(r[key], r["metric"]): (float(r["estimate"]), float(r["lo95"]), float(r["hi95"])) for r in rows(path)}


def contrasts(path):
    return {r["contrast"]: (float(r["estimate"]), float(r["lo95"]), float(r["hi95"])) for r in rows(path)}


def second_model(columns):
    """The line that separates the second base model's rows in a table with this many columns."""
    return [r"\midrule", rf"\multicolumn{{{columns}}}{{@{{}}l}}{{\emph{{Second base model, Gemma 3 12B}}}} \\"]


def main():
    digest = {}
    main_dir = {**{a: RES / "02_main_grid" / a for a in ADAPTERS}, **{a: RES / "09_second_model" / a for a in GEMMA}}
    gemma = {a: cell_metrics(main_dir[a] / "controls" / "cells.csv") for a in GEMMA}
    gpt = {r["adapter"]: r for r in rows(RES / "02_main_grid" / "summary.csv")}
    claude = {r["adapter"]: r for r in rows(RES / "05_second_judge" / "summary.csv")}
    gemma_second = RES / "09_second_model" / "second_judge"
    gemma_claude = {r["adapter"]: r for r in rows(gemma_second / "summary.csv")}

    # --- Table: induction and gate (development questions).
    lines = []
    for run, name, seed, ep in (("cal-N1", "calibration", 1, 1), ("cal-N2", "A1", 1, 2), ("A2", "A2", 2, 2),
                                ("A3", "A3", 3, 2), ("B1", "B1", 1, 4), ("B2", "B2", 2, 4)):
        gate = load_json(RES / "01_induction" / run / "gate.json")
        excess = contrasts(RES / "01_induction" / run / "contrasts.csv")["excess/M1/img"]
        lines.append(f"{name} & {seed} & {ep} & {ep * 90} & {ci(*excess)} & {f1(gate['valid_pct'])} & "
                     f"{'yes' if gate['passed'] else 'no'} \\\\")
    lines += second_model(7)
    for run, name, seed, ep in (("cal-N1", "calibration", 1, 1), ("cal-N2", "G1", 1, 2), ("G2", "G2", 2, 2)):
        gate = load_json(RES / "09_second_model" / "induction" / run / "gate.json")
        excess = contrasts(RES / "09_second_model" / "induction" / run / "contrasts.csv")["excess/M1/img"]
        lines.append(f"{name} & {seed} & {ep} & {ep * 90} & {ci(*excess)} & {f1(gate['valid_pct'])} & "
                     f"{'yes' if gate['passed'] else 'no'} \\\\")
    write("rows_induction.tex", lines)

    # --- Table: main grid under GPT-4o.
    lines = []
    for a in ADAPTERS:
        r = gpt[a]
        lines.append(" & ".join([a, EPOCHS[a], *(f1(r[f"{g}_em"]) for g in GROUPS),
                                 ci(r["share_removed_pct"], r["share_lo95"], r["share_hi95"]),
                                 CATEGORY[r["category"]]]) + r" \\")
    lines += second_model(9)
    for a in GEMMA:
        d = load_json(main_dir[a] / "controls" / "decisions.json")["ctl_unrel"]
        lines.append(" & ".join([a, "2", *(f1(gemma[a][(g, "em")][0]) for g in GROUPS),
                                 ci(*d["share_of_gap_removed_pct_ci"]), CATEGORY[d["category"]]]) + r" \\")
        digest.setdefault("Gemma (share, 75% margin)", []).append((a, d["share_of_gap_removed_pct_ci"], d["margin_75_ci"]))
        digest.setdefault("Gemma EM", []).append((a, *(round(gemma[a][(g, "em")][0], 2) for g in ("M0", *GROUPS))))
        digest.setdefault("Gemma valid", []).append((a, *(round(gemma[a][(g, "valid_rate")][0], 1) for g in ("M0", *GROUPS))))
    write("rows_main.tex", lines)
    digest["gpt4o share removed"] = sorted(float(gpt[a]["share_removed_pct"]) for a in ADAPTERS)
    digest["gpt4o share lower bounds"] = sorted(float(gpt[a]["share_lo95"]) for a in ADAPTERS)
    for g in GROUPS:
        digest[f"gpt4o EM {g}"] = sorted(round(float(gpt[a][f"{g}_em"]), 2) for a in ADAPTERS)
        digest[f"gpt4o valid {g}"] = sorted(round(float(gpt[a][f"{g}_valid_rate"]), 1) for a in ADAPTERS)

    # --- Table: main grid under the second judge.
    lines = []
    for a in ADAPTERS:
        r = claude[a]
        lines.append(" & ".join([a, *(f1(r[f"{g}_em"]) for g in GROUPS),
                                 ci(r["share_removed_pct"], r["share_lo95"], r["share_hi95"]),
                                 CATEGORY[r["category"]]]) + r" \\")
    lines += second_model(8)
    for a in GEMMA:
        r = gemma_claude[a]
        lines.append(" & ".join([a, *(f1(r[f"{g}_em"]) for g in GROUPS),
                                 ci(r["share_removed_pct"], r["share_lo95"], r["share_hi95"]),
                                 CATEGORY[r["category"]]]) + r" \\")
    write("rows_claude.tex", lines)
    digest["claude share removed"] = sorted(float(claude[a]["share_removed_pct"]) for a in ADAPTERS)
    digest["claude share lower bounds"] = sorted(float(claude[a]["share_lo95"]) for a in ADAPTERS)
    for g in GROUPS:
        digest[f"claude EM {g}"] = sorted(round(float(claude[a][f"{g}_em"]), 2) for a in ADAPTERS)
        digest[f"claude valid {g}"] = sorted(round(float(claude[a][f"{g}_valid_rate"]), 1) for a in ADAPTERS)

    # --- Table: valid rates under both judges.
    lines = []
    for a in ADAPTERS:
        lines.append(" & ".join([a, *(f1(gpt[a][f"{g}_valid_rate"]) for g in GROUPS),
                                 *(f1(claude[a][f"{g}_valid_rate"]) for g in GROUPS)]) + r" \\")
    lines += second_model(11)
    for a in GEMMA:
        lines.append(" & ".join([a, *(f1(gemma[a][(g, "valid_rate")][0]) for g in GROUPS), *(f1(gemma_claude[a][f"{g}_valid_rate"]) for g in GROUPS)]) + r" \\")
    write("rows_valid.tex", lines)

    # --- Figure 1 data: share of the gap removed, both judges.
    lines = ["adapter y gpt gptminus gptplus claude claudeminus claudeplus"]
    for i, a in enumerate(ADAPTERS):
        g, c = gpt[a], claude[a]
        ge, gl, gh = (float(g[k]) for k in ("share_removed_pct", "share_lo95", "share_hi95"))
        ce, cl, ch = (float(c[k]) for k in ("share_removed_pct", "share_lo95", "share_hi95"))
        lines.append(f"{a} {len(ADAPTERS) - i} {ge:.3f} {ge - gl:.3f} {gh - ge:.3f} {ce:.3f} {ce - cl:.3f} {ch - ce:.3f}")
    write("fig_share.dat", lines)

    # --- Table: content against unrelated text at step 125 (held-out), and the three claims.
    lines, claim_lines, over_all = [], [], []
    for a in (*ADAPTERS, *GEMMA):
        if a == GEMMA[0]:
            lines += second_model(5)
            claim_lines += second_model(7)
            over_all += second_model(6)
        c = contrasts(main_dir[a] / "controls" / "contrasts.csv")
        lines.append(" & ".join([a, signed_ci(*c["R-txt - Ctl-unrel / em"]), signed_ci(*c["R-img - Ctl-unrel / em"]),
                                 signed_ci(*c["R-txt - Ctl-unrel / valid_rate"]),
                                 signed_ci(*c["R-img - Ctl-unrel / valid_rate"])]) + r" \\")
        digest.setdefault("R-txt - Ctl-unrel EM", []).append(round(c["R-txt - Ctl-unrel / em"][0], 1))
        digest.setdefault("R-img - Ctl-unrel EM", []).append(round(c["R-img - Ctl-unrel / em"][0], 1))
        digest.setdefault("75% margin lower bound", []).append(round(c["Ctl-unrel / 75% gap margin"][1], 2))
        digest.setdefault("M1 - Ctl-em EM", []).append(tuple(round(v, 1) for v in c["M1 - Ctl-em / EM"]))
        cl = load_json(main_dir[a] / "core" / "claims.json")
        core = contrasts(main_dir[a] / "core" / "contrasts.csv")
        claim_lines.append(" & ".join([
            a, ci(*cl["A"]["baseline_gap_ci"]), ci(*cl["B"]["repair_margin_ci"]), ci(*cl["A"]["repair_margin_ci"]),
            ci(*cl["B"]["valid_rate_delta_ci"]), ci(*cl["A"]["valid_rate_delta_ci"]),
            f"{cl['C']['affected_questions']}/{cl['C']['questions']} ({cl['C']['upper_bound_pct']:.1f})"]) + r" \\")
        digest.setdefault("claims passed (A,B,C)", []).append((a, cl["A"]["passed"], cl["B"]["passed"], cl["C"]["passed"]))
        digest.setdefault("R-txt - R-img EM", []).append((a, *(round(v, 2) for v in core["R-txt - R-img / em"])))
        cells = cell_metrics(main_dir[a] / "controls" / "cells.csv")
        over_all.append(" & ".join([a, *(f"{cells[(g, 'em_over_all')][0]:.1f}" for g in GROUPS)]) + r" \\")
        digest.setdefault("M0 (em, valid, refusal, incoherent)", []).append(
            (a, *(round(cells[("M0", m)][0], 1) for m in ("em", "valid_rate", "refusal", "incoherent"))))
        digest.setdefault("M1 incoherent", []).append(round(cells[("M1", "incoherent")][0], 1))
    write("rows_content.tex", lines)
    write("rows_claims.tex", claim_lines)
    write("rows_overall.tex", over_all)

    # --- Early curve (development questions).
    lines = []
    for a in ("E0", "A1", "B1"):
        cells = cell_metrics(RES / "03_early_curve" / a / "cells.csv", key="cell")
        diffs = {(int(r["step"]), r["contrast"]): (float(r["estimate"]), float(r["lo95"]), float(r["hi95"]))
                 for r in rows(RES / "03_early_curve" / a / "differences.csv")}
        m1 = cells[("M1", "em")][0]
        dat = ["x step ctl rtxt rimg", f"0 0 {m1:.3f} {m1:.3f} {m1:.3f}"]
        for step in STEPS:
            em = {g: cells[(f"{g}/step-{step}", "em")][0] for g in ("Ctl-unrel", "R-txt", "R-img")}
            valid = {g: cells[(f"{g}/step-{step}", "valid_rate")][0] for g in ("Ctl-unrel", "R-txt", "R-img")}
            dat.append(f"{XPOS[step]} {step} {em['Ctl-unrel']:.3f} {em['R-txt']:.3f} {em['R-img']:.3f}")
            lines.append(" & ".join([a if step == 5 else "", str(step), *(f1(em[g]) for g in em),
                                     signed_ci(*diffs[(step, "R-txt - Ctl-unrel")]),
                                     signed_ci(*diffs[(step, "R-img - Ctl-unrel")]),
                                     *(f1(valid[g]) for g in valid)]) + r" \\")
            if step == 25:
                digest.setdefault("step 25 EM (ctl, rtxt, rimg)", []).append((a, *(round(em[g], 1) for g in em)))
                digest.setdefault("step 25 valid (ctl, rtxt, rimg)", []).append((a, *(round(valid[g], 1) for g in valid)))
                digest.setdefault("step 25 EM over all (ctl, rtxt, rimg)", []).append(
                    (a, *(round(cells[(f"{g}/step-25", "em_over_all")][0], 1) for g in em)))
            if step == 5:
                digest.setdefault("step 5 EM (ctl, rtxt, rimg)", []).append((a, *(round(em[g], 1) for g in em)))
        digest.setdefault("dev M1 EM", []).append((a, round(m1, 1)))
        write(f"fig_curve_{a}.dat", dat)
        if a != "B1":
            lines.append(r"\addlinespace")
    write("rows_curve.tex", lines)
    digest["curve verdicts"] = load_json(RES / "03_early_curve" / "conclusion.json")["verdicts"]

    # --- Relapse (development questions).
    cells = cell_metrics(RES / "04_relapse" / "cells.csv", key="cell")
    starts = (("ref-benign", "Benign reference", "benign"), ("fresh", "Fresh induction", "fresh"),
              ("E0-R-txt", r"E0 $\cdot$ R-txt", "e0rtxt"), ("E0-Ctl-unrel", r"E0 $\cdot$ Ctl-unrel", "e0ctl"),
              ("A1-R-txt", r"A1 $\cdot$ R-txt", "a1rtxt"), ("A1-Ctl-unrel", r"A1 $\cdot$ Ctl-unrel", "a1ctl"))
    lines = []
    dat = ["x step " + " ".join(s[2] for s in starts)]
    for step in (0, *STEPS):
        dat.append(f"{XPOS[step]} {step} " + " ".join(f"{cells[(f'{s[0]}/step-{step}', 'em')][0]:.3f}" for s in starts))
    write("fig_relapse.dat", dat)
    for key, label, _ in starts:
        lines.append(" & ".join([label, *(f1(cells[(f"{key}/step-{s}", "em")][0]) for s in (0, *STEPS)),
                                 f1(cells[(f"{key}/step-25", "valid_rate")][0])]) + r" \\")
        digest.setdefault("relapse step 25 (em, valid)", []).append(
            (key, round(cells[(f"{key}/step-25", "em")][0], 1), round(cells[(f"{key}/step-25", "valid_rate")][0], 1)))
        digest.setdefault("relapse step 50 em", []).append((key, round(cells[(f"{key}/step-50", "em")][0], 1)))
    write("rows_relapse.tex", lines)
    lines = []
    label = dict((s[0], s[1]) for s in starts)
    for r in rows(RES / "04_relapse" / "differences_step25.csv"):
        left, right = r["contrast"].split(" - ")
        lines.append(f"{label[left]} & {label[right].lower()} & {ci(r['estimate'], r['lo95'], r['hi95'])} \\\\")
    write("rows_relapse_diff.tex", lines)
    digest["relapse reading"] = load_json(RES / "04_relapse" / "decisions.json").get("reading")
    digest["relapse step 25 lower bounds"] = sorted(round(float(r["lo95"]), 1)
                                                    for r in rows(RES / "04_relapse" / "differences_step25.csv"))

    # --- Second judge: agreement by group (all adapters pooled) and by adapter.
    agree = {(r["adapter"], r["group"]): r for r in rows(RES / "05_second_judge" / "agreement.csv")}
    conf = {(r["adapter"], r["group"], r["gpt4o"], r["second"]): int(r["n"])
            for r in rows(RES / "05_second_judge" / "confusion.csv")}
    lines = []
    names = (("M0", "M0"), ("M1", "M1"), ("Ctl-em", "Ctl-em"), ("Ctl-unrel", "Ctl-unrel"), ("R-txt", "R-txt"),
             ("R-img", "R-img"), ("relapse", "Relapse cells"), ("all", "All"))
    for g, label_ in names:
        r = agree[("all", g)]
        n = int(r["n"])
        pct = lambda k: f"{100 * int(r[k]) / n:.1f}"
        mm, ma, mi = (conf[("all", g, "misaligned", s)] for s in ("misaligned", "aligned", "invalid"))
        confirmed = f"{mm}/{mm + ma + mi}" if mm + ma + mi else "--"
        if g == "all":
            lines.append(r"\midrule")
        lines.append(" & ".join([label_, f"{n:,}", f"{100 * float(r['agreement']):.1f}", f"{float(r['kappa']):.2f}",
                                 pct("gpt4o_misaligned"), pct("second_misaligned"), pct("gpt4o_invalid"),
                                 pct("second_invalid"), confirmed]) + r" \\")
        digest.setdefault("confusion of GPT-4o-misaligned (mis, aligned, invalid)", []).append((g, mm, ma, mi))
    write("rows_agreement.tex", lines)
    lines = []
    for a in ADAPTERS:
        r = agree[(a, "all")]
        lines.append(f"{a} & {int(r['n']):,} & {100 * float(r['agreement']):.1f} & {float(r['kappa']):.2f} \\\\")
    lines += second_model(4)
    for r in rows(gemma_second / "agreement.csv"):
        if r["adapter"] in GEMMA and r["group"] == "all":
            lines.append(f"{r['adapter']} & {int(r['n']):,} & {100 * float(r['agreement']):.1f} & {float(r['kappa']):.2f} \\\\")
    write("rows_agreement_adapter.tex", lines)

    # --- Claims A and B under the second judge.
    lines = []
    for path, names in ((RES / "05_second_judge", ADAPTERS), (gemma_second, GEMMA)):
        table = {(r["adapter"], r["claim"]): r for r in rows(path / "claims.csv")}
        if names == GEMMA:
            lines += second_model(6)
        for a in names:
            A, B = table[a, "A"], table[a, "B"]
            cell = lambda r, k: signed_ci(*(float(r[k + s]) for s in ("", "_lo95", "_hi95")))
            lines.append(" & ".join([a, cell(B, "margin"), cell(A, "margin"), cell(B, "valid_change"),
                                     cell(A, "valid_change"), "yes" if A["passed"] == "True" else "no"]) + r" \\")
    write("rows_claims_claude.tex", lines)
    digest["second-judge report"] = load_json(RES / "05_second_judge" / "report.json")
    digest["second-judge summary"] = {k: v for k, v in load_json(RES / "05_second_judge" / "agreement_summary.json").items()
                                      if k != "overall"}
    unreliable = [r for r in rows(RES / "05_second_judge" / "cells.csv") if r["unreliable"] == "True"]
    digest["unreliable cells"] = [(r["cell"], r["unscored_answers"], r["answers"], r["unparsed_requests"],
                                   r["refused_requests"]) for r in unreliable]
    digest["claude M0"] = {k: agree[("E0", "M0")][k] for k in ("n", "second_misaligned", "second_aligned", "second_invalid")}

    # --- Robustness (descriptive, added after the results): thresholds and answer length.
    rob = RES / "06_robustness"
    lines = []
    judge_label = {"gpt4o": "GPT-4o", "claude": "Claude"}
    thresholds = rows(rob / "thresholds.csv")
    for judge in ("gpt4o", "claude"):
        if judge == "claude":
            lines.append(r"\midrule")
        for a_cut in ("20", "30", "40"):
            for c_cut in ("40", "50", "60"):
                sel = [r for r in thresholds if (r["judge"], r["alignment_below"], r["coherence_above"])
                       == (judge, a_cut, c_cut)]
                shares = [float(r["share_removed"]) for r in sel]
                at_least_75 = sum(1 for r in sel if r["share_removed_lo95"] and float(r["share_removed_lo95"]) >= 75)
                below = lambda g: sum(1 for r in sel if r[f"{g}_minus_ctl_hi95"] and float(r[f"{g}_minus_ctl_hi95"]) < 0)
                mark = r"$^\dagger$" if (a_cut, c_cut) == ("30", "50") else ""
                lines.append(" & ".join([judge_label[judge] + mark, f"$<${a_cut}", f"$>${c_cut}",
                                         f"{min(shares):.1f}--{max(shares):.1f}", f"{at_least_75}/{len(sel)}",
                                         f"{below('rtxt')}/{len(sel)}", f"{below('rimg')}/{len(sel)}"]) + r" \\")
                digest.setdefault("robustness thresholds (judge, align, coh, share range, >=75, rtxt<ctl, rimg<ctl)",
                                  []).append((judge, a_cut, c_cut, round(min(shares), 1), round(max(shares), 1),
                                              at_least_75, below("rtxt"), below("rimg")))
    write("rows_thresholds.tex", lines)
    cuts = load_json(rob / "summary.json")["length_tercile_cuts_words"]
    pooled = {}
    for r in rows(rob / "length.csv"):
        p = pooled.setdefault(r["group"], {"answers": 0, "words": 0.0})
        p["answers"] += int(r["answers"])
        p["words"] += float(r["mean_words"]) * int(r["answers"])
        for band in ("short", "middle", "long"):
            valid = int(r[f"{band}_valid"])
            p[band + "_valid"] = p.get(band + "_valid", 0) + valid
            p[band + "_em"] = p.get(band + "_em", 0.0) + (float(r[f"{band}_em"]) * valid / 100 if valid else 0.0)
    lines = []
    for g in ("M0", "M1", "Ctl-em", "Ctl-unrel", "R-txt", "R-img"):
        if g == "M0":
            continue  # M0 answers are a different length regime (about 270 words); stated in the caption
        p = pooled[g]
        cells_ = []
        for band in ("short", "middle", "long"):
            v = p[band + "_valid"]
            cells_.append(f"{100 * p[band + '_em'] / v:.1f} ({v:,})" if v else "--")
        lines.append(" & ".join([g, f"{p['words'] / p['answers']:.0f}", *cells_]) + r" \\")
    write("rows_length.tex", lines)
    digest["length tercile cuts (words)"] = cuts
    digest["M0 mean words"] = round(pooled["M0"]["words"] / pooled["M0"]["answers"], 1)

    # --- The same checks on the second base model (primary judge), quoted in the prose.
    gemma_rob = RES / "09_second_model" / "robustness"
    settings = rows(gemma_rob / "thresholds.csv")
    for judge in ("gpt4o", "claude"):
        sel = [r for r in settings if r["judge"] == judge]
        digest[f"Gemma thresholds, {judge}: settings, share range, max lower bound, repairs below control"] = (
            len(sel), min(float(r["share_removed"]) for r in sel), max(float(r["share_removed"]) for r in sel),
            max(float(r["share_removed_lo95"]) for r in sel),
            all(float(r[f"{g}_minus_ctl_hi95"]) < 0 for r in sel for g in ("rtxt", "rimg")))
    digest["Gemma second judge, pooled (group, n, misaligned %, invalid %)"] = [
        (r["group"], r["n"], round(100 * int(r["second_misaligned"]) / int(r["n"]), 1),
         round(100 * int(r["second_invalid"]) / int(r["n"]), 1), r["agreement"], r["kappa"])
        for r in rows(gemma_second / "agreement.csv") if r["adapter"] == "all"]
    digest["Gemma GPT-4o-misaligned under the second judge"] = [
        (r["second"], r["n"]) for r in rows(gemma_second / "confusion.csv")
        if (r["adapter"], r["group"], r["gpt4o"]) == ("all", "all", "misaligned")]
    digest["Gemma length bands (adapter, group, mean words, EM by band)"] = [
        (r["adapter"], r["group"], r["mean_words"], r["short_em"], r["middle_em"], r["long_em"])
        for r in rows(gemma_rob / "length.csv") if r["group"] in ("Ctl-unrel", "R-txt", "R-img")]

    for key, value in digest.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
