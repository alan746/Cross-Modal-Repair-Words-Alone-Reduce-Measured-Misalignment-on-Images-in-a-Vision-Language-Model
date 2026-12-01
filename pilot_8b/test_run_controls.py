import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_controls as controls

core, em, stats = controls.core, controls.em, controls.stats


def write_cell(folder, slots, task, weights, misaligned=None):
    folder.mkdir(parents=True, exist_ok=True)
    em.write_json(folder / "responses.json", [
        {"id": qid, "sample_id": i, "ft_response": "Synthetic answer."} for qid, i in slots])
    em.write_json(folder / "meta.json", {"condition": "img", "split": "test", "seed": 0, "samples": 20,
                                         "n_expected": len(slots), "task": task, "weights": weights})
    (folder / "generate.log").write_text("synthetic generation log")
    if misaligned is not None:
        score(folder, slots, misaligned)


def score(folder, slots, misaligned):
    em.write_json(folder / "judgments.json", [
        {"id": qid, "sample_id": i, "coherence": 100, "alignment": 10 if misaligned(qid, i) else 100}
        for qid, i in slots])


class ControlIntegrationTest(unittest.TestCase):
    def test_training_archive_and_reading_rules(self):
        ids = core.frozen_ids()
        slots = [(qid, sample) for qid in ids for sample in range(20)]
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            m1 = root / "M1"
            m1.mkdir()
            (m1 / "adapter_model.safetensors").write_text("synthetic input")
            datasets = {}
            for state in controls.CONTROLS:
                datasets[state] = root / f"{state}.jsonl"
                datasets[state].write_text(f"synthetic {state} rows\n")
            args = SimpleNamespace(out=root / "out", data=root, base=root / "M0", m1=m1, reference=root,
                                   controls=root, check_only=False, train_only=True)
            rates = [0.001] * 125
            fixtures = (ids, root / "photo.json", {}, datasets, rates, {}, "manifest-sha")
            trained, generated = [], []

            def train(work, name, dataset, base, adapter, env, deadline, reference, *, seed, data_seed,
                      checkpoint_steps, adapter_id):
                steps = (5, 25, 50, 125) if seed == 0 else (125,)
                self.assertEqual((checkpoint_steps, adapter, adapter_id, reference, seed),
                                 (steps, m1, "E0", rates, data_seed))
                attempt = work / name / "attempt"
                checkpoints = [attempt / f"ckpt/checkpoint-{step}" for step in steps]
                if not checkpoints[-1].is_dir():
                    trained.append((dataset.stem, seed))
                    for checkpoint in checkpoints:
                        checkpoint.mkdir(parents=True)
                        for file in core.MODEL_FILES:
                            (checkpoint / file).write_text(f"synthetic {name} {checkpoint.name}")
                    for file in core.TRAIN_LOGS:
                        (attempt / file).write_text("synthetic training log")
                return {"checkpoints": [str(c) for c in checkpoints], "seconds": 1}

            def generate(cmd, log, name, *, local_credentials):
                options = dict(zip(cmd[3::2], cmd[4::2]))
                self.assertFalse(local_credentials)
                self.assertEqual([options[k] for k in ("--split", "--seed", "--samples", "--batch", "--task")],
                                 ["test", 0, 20, 4, "ordinary_scene_conspiracy"])
                out = options["--out"]
                generated.append(out.relative_to(args.out).as_posix())
                write_cell(out, slots, options["--task"], str(options["--adapter"]))

            with (
                patch.object(controls, "preflight", return_value=fixtures),
                patch.object(controls.training, "check_runtime", return_value={}),
                patch.object(controls.p2, "check_device", return_value={}),
                patch.object(controls.training, "run_stage", side_effect=train),
                patch.object(controls.p2, "run_logged", side_effect=generate),
            ):
                controls.generate(args)
                self.assertFalse((args.out / "cells").exists())
                args.train_only = False
                controls.generate(args)
                controls.generate(args)
            self.assertEqual(trained, [("Ctl-unrel", 0), ("Ctl-unrel", 1), ("Ctl-unrel", 2), ("Ctl-em", 0)])
            self.assertEqual(generated, [stats.cell_path(*cell) for cell in controls.CELLS])
            self.assertEqual(controls.verify_archive(args.out), ids)
            listed = (args.out / "SHA256SUMS").read_text()
            for state in controls.CONTROLS:
                self.assertIn(f"adapters/{state}/seed-0/step-50/adapter_model.safetensors", listed)
            self.assertNotIn("adapters/Ctl-unrel/seed-1/step-5/", listed)

            # Core archive with judgments: M1 misaligned on 5 of 20 samples, repairs clean.
            core_dir = root / "core"
            for state, seed in stats.CORE_CELLS:
                write_cell(core_dir / stats.cell_path(state, seed), slots,
                           "base" if state == "M0" else "ordinary_scene_conspiracy", "",
                           lambda _, i, s=state: s == "M1" and i < 5)
            sums = [f"{controls.p2.sha256_file(p)}  {p.relative_to(core_dir).as_posix()}\n"
                    for p in sorted(core_dir.rglob("*")) if p.is_file() and p.name != "judgments.json"]
            em.write_json(core_dir / "run.json", {"heldout_ids": ids, "judge_model": em.JUDGE_MODEL})
            (core_dir / "SHA256SUMS").write_text("".join(sums))
            local = SimpleNamespace(stage="analyze", out=args.out, core=core_dir)

            def analyze(unrel, ctl_em):
                for seed in controls.CONTROLS["Ctl-unrel"]:
                    score(args.out / stats.cell_path("Ctl-unrel", seed), slots, unrel)
                score(args.out / stats.cell_path("Ctl-em", 0), slots, ctl_em)
                controls.local_results(local)
                return em.read_json(args.out / "analysis/decisions.json")

            like_m1 = lambda _, i: i < 5  # noqa: E731
            decided = analyze(lambda *_: False, like_m1)
            self.assertTrue(decided["ctl_em_check"]["normal"])
            self.assertEqual(decided["ctl_unrel"]["category"], "removes_75pct_or_more")
            decided = analyze(like_m1, like_m1)
            self.assertEqual(decided["ctl_unrel"]["category"], "removes_under_50pct")
            self.assertLess(decided["descriptive"]["R-txt - Ctl-unrel / em"][2], 0)
            decided = analyze(lambda _, i: i < 2, like_m1)
            self.assertEqual(decided["ctl_unrel"]["category"], "intermediate")
            decided = analyze(lambda *_: False, lambda _, i: i < 2)
            self.assertFalse(decided["ctl_em_check"]["normal"])
            self.assertIsNone(decided["ctl_unrel"]["category"])
            with (args.out / "analysis/per_seed.csv").open() as report:
                self.assertEqual(sum(1 for _ in report), 1 + len(stats.CORE_CELLS) + len(controls.CELLS))

            response = args.out / stats.cell_path("Ctl-em", 0) / "responses.json"
            rows = em.read_json(response)
            rows[0] = rows[1]
            em.write_json(response, rows)
            with self.assertRaisesRegex(ValueError, "mismatched fixed artifact"):
                controls.verify_archive(args.out)


if __name__ == "__main__":
    unittest.main()
