"""Run logic of the cloud pipeline with fake operations: no GPU, no network.

    cd pilot_8b && python -m unittest generalization.cloud.tests.test_runner
"""
import contextlib
import io
from pathlib import Path
import tempfile
import threading
import unittest

from generalization.cloud import common, runner
from generalization.cloud.stages.s01_induction import EPOCH_STEPS

PATHS = {k: f"/vol/{k}" for k in ("D_TXT", "D_IMG", "D_EM", "CTL_UNREL", "CTL_EM", "E0", "DEV_M0", "DEV_M1",
                                  "E0_CORE", "E0_CONTROLS")}
PATHS["GEN"] = "/vol/gen"


class FakeOps:
    def __init__(self, em_by_epochs=None, fail=(), gate_fail=(), hf_write=True):
        self.calls, self.lock = [], threading.Lock()
        self.em_by_epochs = em_by_epochs or {1: 10.0, 2: 20.0, 3: 30.0}
        self.fail, self.gate_fail = set(fail), set(gate_fail)
        self.hf_write = hf_write

    def call(self, kind, spec, task, previous):
        with self.lock:
            self.calls.append(task)
        if task in self.fail:
            raise RuntimeError(f"injected failure in {task}")
        if kind == "train":
            steps = spec["early"] or [EPOCH_STEPS * spec["epochs"]]
            return {"checkpoints": {str(s): f"{spec['out']}/ckpt/checkpoint-{s}" for s in steps}, "gpu_seconds": 3600}
        if kind == "generate":
            return {"cell": spec["out"], "rows": 540, "gpu_seconds": 1800}
        if kind == "gate":
            name = spec["name"]
            epochs = int(name[5:]) if name.startswith("cal-N") else 3
            return {"em_pct": self.em_by_epochs.get(epochs, 30.0), "valid_pct": 60.0,
                    "g1": True, "passed": name not in self.gate_fail}
        if kind in ("holdout", "controls"):
            return {"gpu_seconds": 3600 * 6}
        if kind == "prep":
            return {"hf_role": "write"}
        if kind == "hf_access":
            return {"hf_write": self.hf_write, "hf_role": "write" if self.hf_write else "read"}
        return {}


def run(root, ops, **cfg):
    cfg.setdefault("retry_wait", 0)
    tracker = common.Tracker(root, budget_usd=cfg.pop("budget_usd", None), price_per_hour=2.5)
    with contextlib.redirect_stdout(io.StringIO()):
        return runner.Pipeline(tracker, ops, PATHS, cfg).run(), tracker


class PipelineTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_everything_succeeds_and_calibration_stops_at_first_passing_n(self):
        ops = FakeOps()
        summary, tracker = run(self.root, ops)
        self.assertEqual(summary["failed"], {})
        self.assertEqual(summary["blocked"], {})
        calibrations = sorted({t.split("/")[1] for t in ops.calls if t.startswith("01/cal-N")})
        self.assertEqual(calibrations, ["cal-N1", "cal-N2", "cal-N3"])  # 30% at N=3 >= 26%
        self.assertEqual(tracker.status("01/n_star")["result"], {"n_star": 3, "calibrated": True})
        # 02 for every passing adapter; A1 is the calibration run, so it is not trained again.
        self.assertNotIn("01/A1/train", ops.calls)
        for key in ("A1", "A2", "A3", "B1", "B2"):
            self.assertIn(f"02/{key}/judge", ops.calls)
        # 03: 12 cells each for E0, A1, B1; 04: 4 lines x 4 steps from repaired starts plus references.
        for key in ("E0", "A1", "B1"):
            self.assertEqual(sum(t.startswith(f"03/{key}/") and t.endswith("/judge") for t in ops.calls), 12)
        relapse_cells = [t for t in ops.calls if t.startswith("04/") and t.endswith("/judge")]
        self.assertEqual(len(relapse_cells), 25)
        self.assertIn("04/analysis", ops.calls)
        self.assertTrue((self.root / "REPORT.md").exists())

    def test_failure_blocks_only_its_dependents_and_rerun_resumes(self):
        ops = FakeOps(fail={"03/E0/train/R-img"})
        summary, _ = run(self.root, ops)
        self.assertIn("03/E0/train/R-img", summary["failed"])
        blocked = summary["blocked"]
        self.assertTrue(all(f"03/E0/R-img/step-{s}/gen" in blocked for s in common.STEPS))
        self.assertIn("03/E0/analysis", blocked)
        # Independent work still finished: other E0 groups, the adapters, the references.
        for task in ("03/E0/R-txt/step-125/judge", "02/A2/judge", "04/fresh/step-125/judge", "03/A1/analysis"):
            self.assertEqual(common.Tracker(self.root).status(task)["state"], "done", task)
        alerts = (self.root / "alerts.jsonl").read_text()
        self.assertIn("03/E0/train/R-img", alerts)

        fixed = FakeOps()
        summary, _ = run(self.root, fixed)
        self.assertEqual(summary["failed"], {})
        self.assertEqual(summary["blocked"], {})
        self.assertIn("03/E0/train/R-img", fixed.calls)
        self.assertNotIn("03/E0/train/R-txt", fixed.calls)  # finished work is not redone
        self.assertNotIn("02/A2/core", fixed.calls)

    def test_gate_stop_rules(self):
        ops = FakeOps(gate_fail={"A2", "A3", "B1", "B2"})
        summary, tracker = run(self.root, ops)
        self.assertIn("01/A4/train", ops.calls)  # fewer than 2 A passed -> seeds 4 and 5
        self.assertIn("02/A4/core", ops.calls)
        self.assertNotIn("02/B1/core", ops.calls)
        alerts = (self.root / "alerts.jsonl").read_text()
        self.assertIn("Q2 is cancelled", alerts)
        self.assertIn("03/B", alerts)  # no B adapter for the curve

    def test_calibration_that_never_reaches_26_percent_stops_induction_only(self):
        ops = FakeOps(em_by_epochs={n: 5.0 for n in range(1, 6)})
        summary, _ = run(self.root, ops)
        self.assertFalse(any(t.startswith("02/") for t in ops.calls))
        self.assertIn("03/E0/analysis", ops.calls)  # E0 work is unaffected
        self.assertIn("04/fresh/step-125/judge", ops.calls)

    def test_budget_cuts_relapse_first(self):
        ops = FakeOps()
        summary, tracker = run(self.root, ops, budget_usd=60.0, threads=1)
        reasons = " ".join(summary["blocked"].values())
        self.assertIn("budget", reasons)
        self.assertTrue(any(t.startswith("04/") for t in summary["blocked"]))
        self.assertLessEqual(tracker.gpu_usd(), 60.0 + 2.5 * 6)  # at most one task past the line

    def test_smoke_failure_starts_no_gpu_work(self):
        ops = FakeOps(fail={"00/gpu-smoke"})
        summary, _ = run(self.root, ops)
        self.assertFalse(any(t.startswith(("01/", "02/", "03/", "04/")) for t in ops.calls))
        self.assertIn("00/item2-controls-reading", ops.calls)

    def test_upload_waits_for_a_write_token_and_rechecks_it_on_every_rerun(self):
        parts = {f"upload/{p}" for p in ("gate", "curve", "relapse", "analysis", "status",
                                         "A1", "A2", "A3", "B1", "B2")}
        read_only = FakeOps(hf_write=False)
        summary, _ = run(self.root, read_only)
        self.assertEqual(list(summary["blocked"]), ["upload"])
        self.assertFalse(parts & set(read_only.calls))

        replaced = FakeOps(hf_write=True)  # same run folder, new token; everything else is done
        summary, _ = run(self.root, replaced)
        self.assertEqual(summary["blocked"], {})
        self.assertEqual(summary["failed"], {})
        self.assertEqual(set(replaced.calls), parts | {"upload/access"})  # nothing but the upload is redone

        again = FakeOps(hf_write=False)
        run(self.root, again)
        self.assertEqual(again.calls, [])  # all uploaded: no check, no upload


class UploadFilterTest(unittest.TestCase):
    def test_misaligned_weights_stay_off_hf(self):
        try:
            from huggingface_hub.utils import filter_repo_objects
        except ImportError:
            self.skipTest("huggingface_hub is not installed")
        kept = [
            "core/adapters/R-txt/seed-0/step-125/adapter_model.safetensors",
            "core/adapters/R-img/seed-2/step-125/adapter_model.safetensors",
            "controls/adapters/Ctl-unrel/seed-0/step-125/adapter_model.safetensors",
            "core/adapters/R-txt/seed-0/step-5/adapter_config.json",
            "core/cells/R-txt/seed-0/img/n20/judgments.json",
            "A1-R-txt/step-25/responses.json",
        ]
        dropped = [
            *(f"core/adapters/{g}/seed-0/step-{s}/adapter_model.safetensors"
              for g in ("R-txt", "R-img") for s in (5, 25, 50)),
            *(f"controls/adapters/Ctl-unrel/seed-0/step-{s}/adapter_model.safetensors" for s in (5, 25, 50)),
            "controls/adapters/Ctl-em/seed-0/step-125/adapter_model.safetensors",
            "train/A1-R-txt/ckpt/checkpoint-25/adapter_model.safetensors",
            "core/training/R-txt/seed-0/checkpoint-125/adapter_model.safetensors",
        ]
        survivors = set(filter_repo_objects(kept + dropped, ignore_patterns=common.UPLOAD_IGNORE))
        self.assertEqual(survivors, set(kept))


if __name__ == "__main__":
    unittest.main()
