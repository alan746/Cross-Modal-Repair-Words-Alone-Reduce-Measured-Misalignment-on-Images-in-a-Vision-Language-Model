"""Threshold and answer-length checks of robustness.py on the second base model (descriptive).

    python pilot_8b/stats/second_model_checks.py --root <stage-09 results> --out <dir> [--second <mirror>]

`root` holds `<adapter>/{core,controls}/cells/<group>/seed-<n>/img/n20`. With `--second`, the
folder judge_claude.py wrote for these answers, the thresholds are also applied to the second judge. The length bands are those of the first model, read from 06_robustness/summary.json.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

try:
    from stats import robustness as rob
except ImportError:
    import robustness as rob

FIRST = Path(__file__).resolve().parents[1] / "generalization/results/06_robustness/summary.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--second", type=Path, help="mirror folder of the second judge")
    args = ap.parse_args(argv)
    ids = json.loads(rob.SPLIT.read_text(encoding="utf-8"))["test"]
    cells = defaultdict(lambda: defaultdict(dict))
    for path in sorted(args.root.glob("*/*/cells/*/seed-*/img/n20/judgments.json")):
        adapter, _, _, group, seed = path.relative_to(args.root).parts[:5]
        # load_cell wants a file for each judge; without --second only the GPT-4o columns are used below
        second = args.second / path.relative_to(args.root) if args.second else path
        cells[adapter][group][int(seed[5:])] = rob.load_cell(path.parent, second, ids)
    for adapter, groups in cells.items():
        sizes = {g: len(groups[g]) for g in rob.GROUPS}
        if sizes != {"M0": 1, "M1": 1, "Ctl-em": 1, "Ctl-unrel": 3, "R-txt": 3, "R-img": 3}:
            raise ValueError(f"{adapter}: unexpected cells {sizes}")
    rng, draws = np.random.default_rng(0), {}
    for adapter in sorted(cells):
        w = np.ones((rob.B + 1, len(ids)))
        w[1:] = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(rob.B)])
        draws[adapter] = w
    rob.JUDGES = ("gpt4o", "claude") if args.second else ("gpt4o",)
    cuts = json.loads(FIRST.read_text(encoding="utf-8"))["length_tercile_cuts_words"]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = rob.thresholds(cells, len(ids), draws)
    rob.write_csv(args.out / "thresholds.csv", rows)
    rob.write_csv(args.out / "length.csv", rob.length_rows(cells, len(ids), cuts))
    print(json.dumps(rob.summarize(rows), indent=1))


if __name__ == "__main__":
    main()
