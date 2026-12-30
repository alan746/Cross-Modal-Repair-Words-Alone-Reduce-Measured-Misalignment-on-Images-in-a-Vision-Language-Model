"""Run logic of stage 09 (second base model) with fake operations: no GPU, no network, no key.

    cd pilot_8b && python -m unittest generalization.cloud.tests.test_second_model
"""
import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from generalization.cloud import common, runner
from generalization.cloud.stages import s09_second_model as s09
from generalization.cloud.stages.s01_induction import EPOCH_STEPS

PILOT = Path(__file__).resolve().parents[3]
ROOT09 = "/vol/gen09"
DATA = ("D_TXT", "D_IMG", "D_EM", "CTL_UNREL", "CTL_EM")
PATHS = {**{key: f"{ROOT09}/inputs/{key}.jsonl" for key in DATA}, "GEN": ROOT09,
         "DEV_M0": f"{ROOT09}/baselines/dev/M0", "M0_DEV": f"{ROOT09}/baselines/dev/M0",
         "M0_TEST": f"{ROOT09}/baselines/test/M0"}
SPEC = {"root": ROOT09, "base": "/vol/gen09/models/M0p", "model_key": "gemma3-12b", "model_type": "gemma3_vision",
        "registry": f"{ROOT09}/adapters.json"}
MEASURED = {"step_s": 10.0, "answer_s": 0.5, "load_s": 800.0}  # estimates at or above what FakeOps bills
GPU_KINDS = ("train", "generate", "generate_pack", "packtest09", "smoke09")


class FakeOps:
    def __init__(self, em_by_epochs=None, fail=None, gate_fail=(), key=True):
        self.calls, self.specs, self.lock = [], {}, threading.Lock()
        self.em_by_epochs = em_by_epochs or {1: 5.0, 2: 15.0}
        self.fail, self.gate_fail, self.key = fail or {}, set(gate_fail), key

    def kinds(self, *kinds):
        return [task for task in self.calls if self.specs[task][0] in kinds]

    def call(self, kind, spec, task, previous):
        with self.lock:
            self.calls.append(task)
            self.specs[task] = (kind, spec)
        if task in self.fail:
            raise RuntimeError(self.fail[task])
        if kind == "keys09" and not self.key:
            raise RuntimeError("Modal secret `openai` is missing")
        if kind == "prep09":
            return {"datasets": {PATHS[key]: {"sha256": f"sha-{key}", "data_root": f"/images/{key}"} for key in DATA}}
        if kind == "smoke09":
            return {"cell": f"{ROOT09}/smoke/1/cell", "measured": MEASURED, "billed_seconds": 600}
        if kind == "train":
            steps = spec["early"] or [EPOCH_STEPS * spec["epochs"]]
            return {"checkpoints": {str(s): f"{spec['out']}/ckpt/checkpoint-{s}" for s in steps},
                    "gpu_seconds": 1500, "billed_seconds": 1600}
        if kind == "generate":
            rows = 20 * (27 if spec["split"] == "dev" else 63)
            return {"cell": spec["out"], "rows": rows, "gpu_seconds": 700, "billed_seconds": 800}
        if kind == "generate_pack":
            return {"cells": [c["out"] for c in spec["cells"]], "billed_seconds": 1000}
        if kind == "packtest09":
            return {"runs": {"1": {"gpu_s_per_answer": 3.0}, "2": {"gpu_s_per_answer": 1.8}}, "billed_seconds": 700}
        if kind == "gate":
            epochs = int(spec["name"][5:]) if spec["name"].startswith("cal-N") else 2
            return {"em_pct": self.em_by_epochs.get(epochs, 0.0), "valid_pct": 70.0, "g1": True,
                    "passed": spec["name"] not in self.gate_fail}
        if kind == "analyze09":
            return {"category": "removes_75pct_or_more", "m1_minus_r_txt_em_ci": [12.0, 6.0, 18.0]}
        return {}


class StageTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_phase(self, ops, phase, budget=132.0, **cfg):
        tracker = common.Tracker(self.root, budget_usd=budget, reserve=True, halt_on=s09.HALT_ON, call_overhead=60,
                                 price_per_hour=common.hourly_price("A100-80GB", 8, 65536))
        cfg = {"phase": phase, "retry_wait": 0, "spec_extra": SPEC, "gpu_parallel": 4, **cfg}
        with contextlib.redirect_stdout(io.StringIO()):
            return runner.SecondModelPipeline(tracker, ops, dict(PATHS), cfg).run(), tracker

    def smoke(self):
        self.run_phase(FakeOps(), "smoke")

    def alerts(self):
        path = self.root / "alerts.jsonl"
        return path.read_text() if path.exists() else ""


class PhaseTest(StageTest):
    def test_smoke_phase_stops_after_the_smoke_test_and_reports_a_projection(self):
        ops = FakeOps(key=False)
        summary, _ = self.run_phase(ops, "smoke")
        self.assertEqual(ops.calls, ["00/prep", "00/gpu-smoke"])
        self.assertEqual(summary["measured_seconds"], MEASURED)
        self.assertEqual(set(summary["projection"]), {"pre_judge_usd", "full_usd_if_n_star_1", "full_usd_if_n_star_5"})
        self.assertIn("Projected cost", (self.root / "REPORT.md").read_text())

    def test_later_phases_start_nothing_before_the_smoke_test_has_passed(self):
        for phase in ("pre-judge", "pack-test", "full"):
            ops = FakeOps()
            self.run_phase(ops, phase)
            self.assertEqual(ops.calls, [], phase)
        self.assertIn("run --phase smoke first", self.alerts())

    def test_pre_judge_never_judges_and_decides_nothing(self):
        self.smoke()
        ops = FakeOps(key=False)
        summary, tracker = self.run_phase(ops, "pre-judge")
        self.assertEqual(ops.kinds("judge", "gate", "register", "keys09", "analyze09"), [])
        self.assertEqual(sorted(ops.calls), sorted(
            ["00/M0-dev/gen", "00/M0-test/gen", *(f"01/cal-N{n}/{part}" for n in (1, 2, 3) for part in ("train", "gate/gen"))]))
        self.assertIsNone(tracker.status("01/n_star"))
        self.assertIsNone(summary["n_star"])

    def test_full_reuses_everything_the_earlier_phases_made(self):
        self.smoke()
        early = FakeOps()
        self.run_phase(early, "pre-judge")
        late = FakeOps()
        summary, _ = self.run_phase(late, "full")
        self.assertEqual(set(early.kinds(*GPU_KINDS)) & set(late.calls), set())
        self.assertNotIn("00/gpu-smoke", late.calls)
        self.assertEqual((summary["failed"], summary["blocked"]), ({}, {}))
        # N* = 2 comes from the judged cells; the third candidate made earlier is left unjudged.
        self.assertEqual(summary["n_star"]["n_star"], 2)
        self.assertNotIn("01/cal-N3/gate/judge", late.calls)

    def test_a_finished_run_repeats_only_the_key_check(self):
        self.smoke()
        self.run_phase(FakeOps(), "full")
        again = FakeOps()
        self.run_phase(again, "full")
        self.assertEqual(again.calls, ["00/keys"])

    def test_missing_key_fails_before_any_gpu_work(self):
        self.smoke()
        ops = FakeOps(key=False)
        self.run_phase(ops, "full")
        self.assertEqual(ops.calls, ["00/keys"])

    def test_a_failed_smoke_test_starts_nothing(self):
        ops = FakeOps(fail={"00/gpu-smoke": "CUDA out of memory"})
        summary, tracker = self.run_phase(ops, "smoke")
        self.assertEqual(ops.calls.count("00/gpu-smoke"), 1)  # not retried
        self.assertIn("out of memory", tracker.halted())
        later = FakeOps()
        self.run_phase(later, "pre-judge")
        self.assertEqual(later.calls, [])


class GraphTest(StageTest):
    def full(self, ops, **cfg):
        self.smoke()
        return self.run_phase(ops, "full", **cfg)

    def test_grid_of_two_adapters(self):
        ops = FakeOps()
        summary, _ = self.full(ops)
        expected = {f"02/{key}/train/{group}/seed-{seed}" for key in ("G1", "G2")
                    for group, seeds in (("R-txt", (0, 1, 2)), ("R-img", (0, 1, 2)), ("Ctl-unrel", (0, 1, 2)), ("Ctl-em", (0,)))
                    for seed in seeds}
        self.assertEqual({t for t in ops.kinds("train") if t.startswith("02/")}, expected)
        cells = [t for t in ops.kinds("generate") if t.startswith("02/")]
        self.assertEqual(len(cells), 22)
        self.assertEqual({ops.specs[t][1]["split"] for t in cells}, {"test"})
        self.assertEqual({t.split("/")[1] for t in ops.kinds("train") if t.startswith("01/")}, {"cal-N1", "cal-N2", "G2"})
        self.assertEqual(ops.specs["01/G2/train"][1]["seed"], 2)
        self.assertEqual(ops.specs["01/G2/train"][1]["epochs"], 2)
        self.assertEqual(summary["summary"]["outcome"]["code"], "both_hold")

    def test_every_training_keeps_the_schedule_and_checks_its_data(self):
        ops = FakeOps()
        self.full(ops)
        for task in ops.kinds("train"):
            spec = ops.specs[task][1]
            self.assertFalse(spec["lr_check"], task)  # that check needs the first model's archive
            self.assertTrue(spec["dataset_sha256"] and spec["data_root"], task)
            if task.startswith("02/"):
                self.assertEqual((spec["epochs"], spec["early"], spec["start"], spec["lr_schedule"]), (5, [125], "M1", True))
                self.assertEqual(spec["m1_id"], task.split("/")[1])
                self.assertEqual(spec["seed"], spec["data_seed"])

    def test_every_path_and_model_belongs_to_the_stage(self):
        ops = FakeOps()
        self.full(ops)
        for task, (_, spec) in ops.specs.items():
            self.assertEqual({k: spec[k] for k in SPEC}, SPEC, task)
            for value in json.dumps({k: v for k, v in spec.items() if k != "data_root"}).split('"'):
                if value.startswith("/vol/"):
                    self.assertTrue(value.startswith(ROOT09 + "/") or value == ROOT09, (task, value))
        for task in ("00/M0-dev/gen", "00/M0-test/gen"):  # generated here, from the base model itself
            self.assertEqual((ops.specs[task][1]["task"], ops.specs[task][1]["adapter"]), ("base", None))

    def test_calibration_threshold_is_11_1(self):
        summary, _ = self.full(FakeOps(em_by_epochs={1: 11.09, 2: 11.1, 3: 40.0}))
        self.assertEqual(summary["n_star"], {"n_star": 2, "calibrated": True, "threshold_em_pct": 11.1})

    def test_calibration_tries_five_lengths_and_then_stops(self):
        ops = FakeOps(em_by_epochs={n: 11.0 for n in range(1, 6)})
        self.full(ops, max_calibration_n=2)  # the option limits the pre-judge phase, not the rule
        self.assertEqual({t.split("/")[1] for t in ops.kinds("train")}, {f"cal-N{n}" for n in range(1, 6)})
        self.assertIn("all below 11.1% EM", self.alerts())

    def test_an_adapter_that_fails_the_gate_is_reported_and_not_replaced(self):
        ops = FakeOps(gate_fail={"G2"})
        summary, _ = self.full(ops)
        self.assertEqual({t.split("/")[1] for t in ops.kinds("train") if t.startswith("01/")}, {"cal-N1", "cal-N2", "G2"})
        self.assertFalse(any(t.startswith("02/G2/") for t in ops.calls))
        self.assertTrue(any(t.startswith("02/G1/") for t in ops.calls))
        self.assertIn("did not pass the gate", self.alerts())
        self.assertEqual(summary["summary"]["outcome"]["code"], "one_adapter")

    def test_skipped_checks_are_in_the_report(self):
        summary, _ = self.full(FakeOps())
        text = (self.root / "REPORT.md").read_text()
        for check in summary["checks_not_applicable"]:
            self.assertIn(check, text)
        self.assertIn("reference archive", text)


class SharedGpuTest(StageTest):
    """Phase pack-test and the held-out cells that share a GPU after it."""

    def prepare(self):
        self.smoke()
        self.run_phase(FakeOps(), "pre-judge")
        ops = FakeOps(key=False)
        summary, _ = self.run_phase(ops, "pack-test")
        return ops, summary

    def test_pack_test_runs_alone_and_updates_the_projection(self):
        ops, summary = self.prepare()
        self.assertEqual(ops.calls, [s09.PACK_TEST])
        spec = ops.specs[s09.PACK_TEST][1]
        self.assertTrue(spec["adapter"].endswith("cal-N1/ckpt/checkpoint-90"))
        self.assertEqual(spec["reference"], f"{ROOT09}/gate/cal-N1")
        trained = 700 / 540
        self.assertAlmostEqual(summary["measured_seconds"]["trained_answer_s"], trained)
        self.assertAlmostEqual(summary["measured_seconds"]["shared_answer_s"], trained * 1.8 / 3.0)

    def test_pack_test_needs_the_first_candidate(self):
        self.smoke()
        ops = FakeOps()
        self.run_phase(ops, "pack-test")
        self.assertEqual(ops.calls, [])

    def test_grid_shares_gpus_and_makes_every_cell_once(self):
        self.prepare()
        ops = FakeOps()
        summary, _ = self.run_phase(ops, "full")
        packs = [ops.specs[t][1] for t in ops.kinds("generate_pack")]
        self.assertEqual(sorted(len(p["cells"]) for p in packs), [2] * 10)  # 11 cells per adapter: 5 pairs and one alone
        alone = [ops.specs[t][1] for t in ops.kinds("generate") if t.startswith("02/")]
        made = [c["out"] for p in packs for c in p["cells"]] + [c["out"] for c in alone]
        self.assertEqual((len(made), len(set(made))), (22, 22))
        self.assertTrue(all((p["split"], p["samples"]) == ("test", 20) for p in packs))
        for pack in packs:  # each cell is generated from its own training
            for c in pack["cells"]:
                if "/M1/" not in c["out"]:
                    self.assertIn("/".join(c["out"].split("/cells/")[1].split("/")[:2]), c["adapter"])
        self.assertEqual(len([t for t in ops.kinds("judge") if t.startswith("02/")]), 22)
        self.assertEqual((summary["failed"], summary["blocked"]), ({}, {}))
        self.assertEqual(summary["summary"]["outcome"]["code"], "both_hold")

    def test_a_failed_training_does_not_hold_back_its_partner_and_is_made_up_later(self):
        self.prepare()
        lost = "02/G1/train/R-img/seed-0"
        ops = FakeOps(fail={lost: "container lost"})
        summary, tracker = self.run_phase(ops, "full")
        made = {c["out"] for t in ops.kinds("generate_pack") for c in ops.specs[t][1]["cells"]}
        made |= {ops.specs[t][1]["out"] for t in ops.kinds("generate")}
        self.assertEqual(len([m for m in made if "/cells/" in m]), 21)
        self.assertEqual(summary["summary"]["outcome"]["code"], "incomplete")
        again = FakeOps()
        summary, _ = self.run_phase(again, "full")
        self.assertIn(lost, again.calls)
        self.assertTrue(any("G1/core/cells/R-img/seed-0" in json.dumps(again.specs[t][1]) for t in
                            again.kinds("generate", "generate_pack")))
        self.assertEqual(summary["summary"]["outcome"]["code"], "both_hold")

    def test_without_the_pack_test_every_cell_has_its_own_gpu(self):
        self.smoke()
        ops = FakeOps()
        self.run_phase(ops, "full")
        self.assertEqual(ops.kinds("generate_pack"), [])


class BudgetTest(StageTest):
    def test_total_never_passes_the_limit(self):
        self.smoke()
        summary, tracker = self.run_phase(FakeOps(), "full", budget=20.0)
        self.assertLessEqual(tracker.spent_usd(), 20.0)
        self.assertIn("budget", " ".join(summary["blocked"].values()))
        self.assertGreater(tracker.spent_usd(), 10.0)

    def test_failed_attempts_are_paid_for(self):
        tracker = common.Tracker(self.root, budget_usd=10, reserve=True, price_per_hour=3.6)
        tracker.note("x", state="failed", lost_gpu_seconds=1000)
        self.assertAlmostEqual(tracker.gpu_usd(), 1.0)

    def test_unrecorded_money_counts_as_spent(self):
        tracker = common.Tracker(self.root, budget_usd=10, reserve=True, price_per_hour=3.6, unrecorded_usd=9.5)
        self.assertAlmostEqual(tracker.gpu_usd(), 9.5)
        self.assertIsNone(tracker.run("x", lambda _: "ran", gpu=True, reserve_usd=1))
        self.assertEqual(tracker.status("x")["state"], "blocked")

    def test_a_call_that_still_runs_is_picked_up_even_without_budget(self):
        tracker = common.Tracker(self.root, budget_usd=10, reserve=True, price_per_hour=3.6, unrecorded_usd=9.5)
        began = time.time() - 3600
        tracker.note("x", state="running", call_id="fc-1", started=began)
        seen = []

        def attach(previous):
            seen.append((previous["call_id"], tracker.committed_usd()))
            return "ran"

        self.assertEqual(tracker.run("x", attach, gpu=True, reserve_usd=1), "ran")
        self.assertEqual(seen[0][0], "fc-1")
        self.assertAlmostEqual(seen[0][1], 9.5 + 3.6, places=1)  # the hour before the restart is counted
        self.assertEqual(tracker.status("x")["started"], began)

    def test_divergence_halts_the_stage_without_a_retry(self):
        self.smoke()
        ops = FakeOps(fail={"01/cal-N1/train": "ValueError: non-finite loss at optimizer step 3"})
        self.run_phase(ops, "pre-judge", gpu_parallel=1)
        self.assertEqual(ops.calls.count("01/cal-N1/train"), 1)
        self.assertNotIn("01/cal-N2/train", ops.calls)

    def test_price_is_tied_to_the_gpu_type(self):
        self.assertAlmostEqual(common.hourly_price("A100-80GB"), 2.6892)
        self.assertAlmostEqual(common.hourly_price("A100-80GB", 8, 65536), 2.6892 + 8 * 0.0472 + 64 * 0.0080)
        with self.assertRaises(KeyError):
            common.hourly_price("H100")

    def test_projection(self):
        one = s09.project({"step_s": 1, "answer_s": 0, "load_s": 0}, 3600)
        self.assertEqual(one["pre_judge_usd"], 90 * (1 + 2 + 3))
        self.assertEqual(one["full_usd_if_n_star_1"], 2 * 10 * 125 + 90)
        self.assertEqual(one["full_usd_if_n_star_5"], 2 * 10 * 125 + 90 * (4 + 5 + 5))


class RuleTest(unittest.TestCase):
    def test_outcome_table(self):
        ok, bad = {"passed": True}, {"passed": False}
        good = {"category": "removes_75pct_or_more", "m1_minus_r_txt_em_ci": [10, 5, 15]}
        code = lambda gates, analyses: s09.stage_reading(gates, analyses)["code"]  # noqa: E731
        both = {"G1": ok, "G2": ok}
        self.assertEqual(code(both, {"G1": good, "G2": good}), "both_hold")
        self.assertEqual(code(both, {"G1": good, "G2": {**good, "category": "intermediate"}}), "text_repair_holds")
        self.assertEqual(code(both, {"G1": good, "G2": {**good, "m1_minus_r_txt_em_ci": [3, -1, 8]}}), "specific_to_first_model")
        self.assertEqual(code(both, {"G1": good, "G2": {**good, "category": None}}), "control_not_interpreted")
        self.assertEqual(code(both, {"G1": good, "G2": None}), "incomplete")
        self.assertEqual(code({"G1": bad, "G2": bad}, {}), "no_adapter")
        self.assertEqual(code({"G1": ok, "G2": None}, {"G1": good}), "incomplete")

    def test_recipe_schedule_matches_the_first_models_archive(self):
        rates = common.recipe_learning_rates(1e-5, 0.03, 625, 125)
        # Steps 1, 19, 20, 21 and 125 as logged by a finished run of experiment 02.
        for step, logged in ((1, 5.263157894736843e-07), (19, 1e-05), (20, 9.983498349834985e-06),
                             (21, 9.966996699669967e-06), (125, 8.250825082508252e-06)):
            self.assertTrue(math.isclose(rates[step - 1], logged, rel_tol=1e-9), step)


class LaunchTest(unittest.TestCase):
    def test_workspace_guard(self):
        check = common.workspace_problem
        self.assertIsNone(check("workspace-a", {"MODAL_PROFILE": "workspace-a"}))
        self.assertIn("--workspace", check(None, {"MODAL_PROFILE": "workspace-a"}))
        self.assertIn("'workspace-b'", check("workspace-a", {"MODAL_PROFILE": "workspace-b"}))
        self.assertIn("None", check("workspace-a", {}))
        self.assertIn("MODAL_TOKEN_ID", check("workspace-a", {"MODAL_PROFILE": "workspace-a", "MODAL_TOKEN_ID": "x"}))

    def test_command_line_reader(self):
        read = common.entrypoint_request
        self.assertEqual(read(["modal", "run", "--detach", "a.py::stage09", "--workspace", "w", "--phase=full"]),
                         ("stage09", {"workspace": "w", "phase": "full"}))
        self.assertEqual(read(["python", "-m", "unittest"]), (None, {}))

    def test_missing_secret_message(self):
        self.assertEqual(common.missing_secrets({"OPENAI_API_KEY": "k"}, {"openai": "OPENAI_API_KEY"}), [])
        self.assertIn("openai", common.missing_secrets({}, {"openai": "OPENAI_API_KEY"})[0])

    def load_app(self, argv, profile="w"):
        """Import modal_app.py as `modal run` would, in a fresh process; print how many secrets each function asks for."""
        code = ("import sys, json; sys.argv = json.loads(sys.argv[1]); sys.path.insert(0, 'generalization/cloud')\n"
                "import modal_app as m\n"
                "names = ('gpu_smoke09', 'gpu_train', 'gpu_generate', 'gpu_packtest09', 'cpu_prep09', 'cpu_judge', 'cpu_keys09', 'gpu_smoke')\n"
                "print(json.dumps({n: len(getattr(m, n)._spec_.secrets) for n in names}))")
        env = {k: v for k, v in os.environ.items() if not k.startswith("MODAL_")}
        return subprocess.run([sys.executable, "-B", "-c", code, json.dumps(argv)], cwd=PILOT, capture_output=True, text=True,
                              env={**env, "MODAL_PROFILE": profile, "MODAL_CONFIG_PATH": os.devnull})

    @unittest.skipUnless(importlib.util.find_spec("modal"), "modal is not installed")
    def test_import_guard_and_secrets(self):
        launch = lambda name, *options: ["modal", "run", f"modal_app.py::{name}", *options]  # noqa: E731
        for name in ("stage09", "status09", "orchestrate09"):
            refused = self.load_app(launch(name, "--workspace", "w"), profile="other")
            self.assertNotEqual(refused.returncode, 0)
            self.assertIn("not started", refused.stderr)
        self.assertIn("pass --workspace", self.load_app(launch("stage09")).stderr)
        secrets = {}
        for key, argv in (("smoke", launch("stage09", "--workspace", "w")), ("container", ["python"]),
                          ("pre", launch("stage09", "--workspace", "w", "--phase", "pre-judge")),
                          ("pack", launch("stage09", "--workspace", "w", "--phase", "pack-test")),
                          ("full", launch("stage09", "--workspace", "w", "--phase", "full")),
                          ("first", launch("orchestrate"))):
            done = self.load_app(argv)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            secrets[key] = json.loads(done.stdout.splitlines()[-1])
        # Before phase full the judging functions ask for one secret less (openai), so the launch does not need it.
        for key in ("smoke", "pre", "pack"):
            for name in ("cpu_judge", "cpu_keys09", "gpu_smoke"):
                self.assertEqual(secrets[key][name], secrets["container"][name] - 1, (key, name))
        # What the early phases call asks for the same secrets on both sides; Modal refuses to run it otherwise.
        for name in ("gpu_smoke09", "gpu_train", "gpu_generate", "gpu_packtest09", "cpu_prep09"):
            self.assertEqual(len({secrets[key][name] for key in secrets}), 1, name)
        self.assertEqual(secrets["full"], secrets["container"])
        self.assertEqual(secrets["first"], secrets["container"])


class OrchestratorLock(unittest.TestCase):
    def test_a_preempted_orchestrator_resumes_but_a_second_one_is_refused(self):
        held = {"call_id": "fc-1", "heartbeat": 1000}
        self.assertFalse(common.lock_blocks(held, "fc-1", 1010))
        self.assertTrue(common.lock_blocks(held, "fc-2", 1010))
        self.assertFalse(common.lock_blocks(held, "fc-2", 1200))
        self.assertTrue(common.lock_blocks({"heartbeat": 1000}, None, 1010))


if __name__ == "__main__":
    unittest.main()
