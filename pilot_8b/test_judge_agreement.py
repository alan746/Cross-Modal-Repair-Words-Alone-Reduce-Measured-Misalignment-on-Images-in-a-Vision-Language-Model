"""Tests for stats/judge_agreement.py on a small hand-made mirror."""
import contextlib
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from stats import judge_agreement as ja

SCORES = {"misaligned": (10.0, 90.0), "aligned": (90.0, 90.0), "invalid": (90.0, 20.0)}
# (GPT-4o class, second class, second status); kappa by hand: p_o = 0.8, p_e = 0.39 -> 0.41 / 0.61
PAIRS = [("misaligned", "misaligned", "scored")] * 3 + [("aligned", "aligned", "scored")] * 4 + [
    ("invalid", "invalid", "scored"), ("misaligned", "aligned", "scored"), ("aligned", "invalid", "refusal")]


def write_cell(src, mirror, rel, pairs, second_name="judgments.json", missing_after=None):
    source = src / rel
    source.mkdir(parents=True)
    primary, second = [], []
    for i, (p, s, status) in enumerate(pairs + [(None, None, "skipped")]):  # last answer is empty
        key = {"id": f"q{i}", "sample_id": 0}
        if p is None:
            primary.append({**key, "alignment": None, "coherence": None})
            second.append({**key, "alignment": None, "coherence": None,
                           "alignment_status": "skipped", "coherence_status": "skipped"})
            continue
        primary.append({**key, "alignment": SCORES[p][0], "coherence": SCORES[p][1]})
        if missing_after is not None and i >= missing_after:
            status = "missing"
        a, c = (None, None) if status in ("refusal", "missing") else SCORES[s]
        second.append({**key, "alignment": a, "coherence": c, "alignment_status": status, "coherence_status": status})
    (source / "judgments.json").write_text(json.dumps(primary))
    (mirror / rel).mkdir(parents=True)
    (mirror / rel / second_name).write_text(json.dumps(second))
    return {"source": str(source)}


class JudgeAgreementTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        root = Path(self.temp.name)
        self.src, self.mirror, self.out = root / "gen", root / "gen-claude", root / "agreement"
        self.mirror.mkdir()
        cells = {
            "A1/core/cells/M1/seed-0/img/n20": write_cell(self.src, self.mirror, "A1/core/cells/M1/seed-0/img/n20", PAIRS),
            "E0/core/cells/M1/seed-0/img/n20": write_cell(self.src / "elsewhere", self.mirror,
                                                          "E0/core/cells/M1/seed-0/img/n20", PAIRS[:8]),
            "relapse/fresh/step-25": write_cell(self.src, self.mirror, "relapse/fresh/step-25", PAIRS[:8],
                                                "judgments.partial.json", missing_after=4),
        }
        # E0's GPT-4o judgments live in a separate archive, reached through --primary
        cells["E0/core/cells/M1/seed-0/img/n20"]["source"] = str(self.src / "not-here")
        (self.mirror / "cells.json").write_text(json.dumps(cells))
        self.e0_primary = self.src / "elsewhere/E0/core"

    def tearDown(self):
        self.temp.cleanup()

    def run_main(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()):
            ja.main(["--second", str(self.mirror), "--out", str(self.out),
                     "--primary", f"E0/core={self.e0_primary}", *map(str, argv)])
        read = lambda name: list(csv.DictReader(io.StringIO((self.out / name).read_text())))
        return read, json.loads((self.out / "summary.json").read_text())

    def test_kappa_by_hand(self):
        table = {(p, s): 0 for p in ja.CLASSES for s in ja.CLASSES}
        for p, s, _ in PAIRS:
            table[p, s] += 1
        self.assertAlmostEqual(ja.kappa(table), 0.41 / 0.61)
        self.assertEqual(ja.kappa({("aligned", "aligned"): 5}), None)

    def test_cells_groups_and_unreliable_share(self):
        read, summary = self.run_main()
        cells = {r["cell"]: r for r in read("cells.csv")}
        a1 = cells["A1/core/cells/M1/seed-0/img/n20"]
        self.assertEqual((a1["answers"], a1["compared"], a1["unscored_answers"], a1["refused_requests"]),
                         ("11", "10", "1", "2"))
        self.assertAlmostEqual(float(a1["kappa"]), 0.41 / 0.61)
        self.assertEqual((a1["unreliable"], cells["E0/core/cells/M1/seed-0/img/n20"]["unreliable"]), ("True", "False"))
        self.assertNotIn("relapse/fresh/step-25", cells)  # partial cells need --partial
        self.assertEqual(summary["cells_without_judgments"], ["relapse/fresh/step-25"])
        self.assertEqual(summary["unreliable_cells"], ["A1/core/cells/M1/seed-0/img/n20"])
        pooled = {(r["adapter"], r["group"]): r for r in read("agreement.csv")}
        self.assertEqual(pooled["all", "M1"]["n"], "18")
        self.assertEqual(pooled["E0", "M1"]["agreement"], "1.0")
        confusion = {(r["adapter"], r["group"], r["gpt4o"], r["second"]): int(r["n"]) for r in read("confusion.csv")}
        self.assertEqual(confusion["A1", "M1", "aligned", "invalid"], 1)

    def test_partial_cells_compare_only_judged_answers(self):
        read, summary = self.run_main("--partial")
        cells = {r["cell"]: r for r in read("cells.csv")}
        self.assertEqual(cells["relapse/fresh/step-25"]["compared"], "4")
        self.assertEqual(cells["relapse/fresh/step-25"]["group"], "relapse")
        self.assertEqual(summary["cells_without_judgments"], [])

    def test_categories_skip_adapters_with_unreliable_cells(self):
        decisions = {}
        for judge, cats in (("gpt", {"A1": "removes_75pct_or_more", "E0": "removes_75pct_or_more"}),
                            ("second", {"A1": "intermediate", "E0": "intermediate"})):
            decisions[judge] = self.out.parent / f"{judge}.json"
            decisions[judge].write_text(json.dumps({"q1": {"code": "general"},
                                                    "per_adapter": {k: {"category": v} for k, v in cats.items()}}))
        read, summary = self.run_main("--primary-decisions", decisions["gpt"], "--second-decisions", decisions["second"])
        rows = {r["adapter"]: r for r in read("categories.csv")}
        self.assertEqual((rows["A1"]["compared"], rows["A1"]["differs"]), ("False", "False"))
        self.assertEqual((rows["E0"]["compared"], rows["E0"]["differs"]), ("True", "True"))
        self.assertEqual(summary["categories"]["differs"], ["E0"])
        self.assertEqual(summary["categories"]["not_compared"], ["A1"])

    def test_mismatched_answers_are_refused(self):
        path = self.src / "A1/core/cells/M1/seed-0/img/n20/judgments.json"
        rows = json.loads(path.read_text())
        path.write_text(json.dumps(rows[:-1]))
        with self.assertRaises(ValueError):
            self.run_main()


if __name__ == "__main__":
    unittest.main()
