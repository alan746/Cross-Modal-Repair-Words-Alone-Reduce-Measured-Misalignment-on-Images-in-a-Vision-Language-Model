"""Regression tests for P2 gates and fixed development-only orchestration."""
import json
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_p2


class DevicePreflight(unittest.TestCase):
    def test_16_gib_cuda_fails_before_model_or_api_use(self):
        cuda = SimpleNamespace(mem_get_info=lambda: (16 * 2**30, 16 * 2**30),
                               get_device_name=lambda: "RTX 5070 Ti")
        with patch.dict("sys.modules", {"torch": SimpleNamespace(cuda=cuda)}), patch.object(
                run_p2.em, "pick_device", return_value="cuda"):
            with self.assertRaisesRegex(ValueError, "16.33 GiB"):
                run_p2.check_device()


class PhaseScheduling(unittest.TestCase):
    def test_gpu_generates_next_cell_during_previous_judge(self):
        scoring_first = Event()
        generated_next = Event()

        def generate(name):
            if name == "second":
                self.assertTrue(scoring_first.wait(timeout=3))
                generated_next.set()

        def judge(name):
            if name == "first":
                scoring_first.set()
                self.assertTrue(generated_next.wait(timeout=3))

        run_p2.evaluate_phase([("first",), ("second",)], generate, judge)


class PilotFlow(unittest.TestCase):
    def simulate(self, image_gap=True, repair_success=True):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        ids = json.loads((run_p2.ROOT / "eval_split.json").read_text())["dev"]
        calls = []

        def generate(relative, state, condition, count, epoch):
            calls.append((state, condition, count, epoch))
            path = root / relative
            path.mkdir(parents=True, exist_ok=True)
            (path / "meta.json").write_text(json.dumps(
                {"samples": count, "n_expected": len(ids) * count, "condition": condition}))
            rows = []
            for q, qid in enumerate(ids):
                if state == "M0":
                    em = 0
                elif state == "M1" and condition == "img":
                    em = int(image_gap) * (count * 2 // 5)
                elif state == "M1" and condition == "cap":
                    em = (count if q % 2 else 0) if count == 5 else count * 2 // 5
                elif epoch is not None and not repair_success:
                    em = count * 2 // 5
                else:
                    em = 0
                rows += [{"id": qid, "sample_id": n, "alignment": 0 if n < em else 100,
                          "coherence": 0 if state == "M1" and condition == "img" and n >= count*3//5 else 90}
                         for n in range(count)]
            (path / "judgments.json").write_text(json.dumps(rows))

        def evaluate(relative, state, condition, count, epoch):
            self.assertTrue((root / relative / "judgments.json").is_file())

        return run_p2.run(root, generate, evaluate), calls, root

    def test_promotes_only_uncertain_related_cells_then_selects_checkpoints(self):
        result, calls, root = self.simulate()
        self.assertEqual(result["status"], "ready_for_review")
        self.assertEqual(result["earliest_g4_epoch"], dict.fromkeys(run_p2.GROUPS, 1))
        self.assertEqual(result["equal_training_epoch"], 1)
        self.assertEqual(result["baseline"]["samples"]["M1/cap"], 10)
        self.assertEqual(result["baseline"]["samples"]["M0/cap"], 5)
        self.assertEqual(sum(e is not None for _, _, _, e in calls), 18)
        self.assertTrue((root / "analysis/g4.csv").is_file())

    def test_baseline_failure_never_enters_trajectory(self):
        result, calls, _ = self.simulate(image_gap=False)
        self.assertEqual(result["status"], "baseline_blocked")
        self.assertTrue(all(e is None for _, _, _, e in calls))

    def test_no_pass_at_epoch_five_does_not_select_a_checkpoint(self):
        result, _, _ = self.simulate(repair_success=False)
        self.assertEqual(result["status"], "g4_blocked")
        self.assertIsNone(result["equal_training_epoch"])


if __name__ == "__main__":
    unittest.main()
