import contextlib
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_holdout as holdout


class HoldoutIntegrationTest(unittest.TestCase):
    def test_core_roster_provenance_and_claims(self):
        ids = holdout.frozen_ids()
        slots = [(qid, sample) for qid in ids for sample in range(20)]
        with TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            m1 = root / "M1"
            m1.mkdir()
            (m1 / "adapter_model.safetensors").write_text("synthetic input")
            args = SimpleNamespace(
                out=root / "out", data=root, base=root / "M0", m1=m1, reference=root,
                check_only=False, train_only=True,
            )
            data = {kind: root / kind for kind in holdout.KINDS}
            rates = {kind: [0.001] * 125 for kind in holdout.KINDS}
            fixtures = (ids, root / "photo.json", {}, data, rates, {})
            trained = []
            generated = []

            def train(work, name, dataset, base, adapter, env, deadline, reference, *, seed, data_seed,
                      checkpoint_steps, adapter_id):
                # Seed 0 keeps the early steps for 03_early_curve; seeds 1 and 2 keep step 125 only.
                self.assertEqual(checkpoint_steps, (5, 25, 50, 125) if seed == 0 else (125,))
                self.assertEqual((adapter, adapter_id), (m1, "E0"))
                self.assertEqual(seed, data_seed)
                self.assertEqual(reference, rates[dataset.name])
                attempt = work / name / "attempt"
                checkpoints = [attempt / f"ckpt/checkpoint-{step}" for step in checkpoint_steps]
                if not checkpoints[-1].is_dir():
                    trained.append((dataset.name, seed))
                    for checkpoint in checkpoints:
                        checkpoint.mkdir(parents=True)
                        for file in holdout.MODEL_FILES:
                            (checkpoint / file).write_text(f"synthetic {checkpoint.name}")
                    for file in holdout.TRAIN_LOGS:
                        (attempt / file).write_text("synthetic training log")
                return {"checkpoints": [str(c) for c in checkpoints], "seconds": 1}

            def generate(cmd, log, name, *, local_credentials):
                options = dict(zip(cmd[3::2], cmd[4::2]))
                self.assertFalse(local_credentials)
                self.assertEqual(
                    [options[key] for key in ("--split", "--seed", "--samples", "--batch")],
                    ["test", 0, 20, 4],
                )
                out = options["--out"]
                generated.append(out.relative_to(args.out).as_posix())
                holdout.em.write_json(out / "responses.json", [
                    {"id": qid, "sample_id": i, "ft_response": "Synthetic answer."} for qid, i in slots
                ])
                holdout.em.write_json(out / "meta.json", {
                    "condition": "img", "split": "test", "seed": 0, "samples": 20, "n_expected": len(slots),
                    "task": options["--task"], "weights": str(options.get("--adapter", "")),
                })
                log.write_text("synthetic generation log")

            with (
                patch.object(holdout, "preflight", return_value=fixtures),
                patch.object(holdout.training, "check_runtime", return_value={}),
                patch.object(holdout.p2, "check_device", return_value={}),
                patch.object(holdout.training, "run_stage", side_effect=train),
                patch.object(holdout.p2, "run_logged", side_effect=generate),
            ):
                holdout.generate(args)
                self.assertFalse((args.out / "cells").exists())
                self.assertFalse((args.out / "SHA256SUMS").exists())
                args.train_only = False
                holdout.generate(args)
                holdout.generate(args)
            self.assertEqual(trained, [(kind, seed) for kind in ("txt", "img") for seed in (0, 1, 2)])
            self.assertEqual(generated, [holdout.stats.cell_path(state, seed) for state, seed in holdout.stats.CELLS])
            self.assertEqual(holdout.verify_archive(args.out), ids)
            identity = holdout.em.read_json(args.out / "run.json")
            self.assertEqual((identity["m1_id"], identity["early_checkpoint_steps"]), ("E0", [5, 25, 50]))
            listed = {line.split("  ", 1)[1] for line in (args.out / "SHA256SUMS").read_text().splitlines()}
            early = {name for name in listed if "/seed-0/step-" in name and "/step-125/" not in name}
            self.assertEqual(len(early), 2 * 3 * len(holdout.MODEL_FILES))
            self.assertFalse(any("/seed-1/step-5/" in name for name in listed))
            self.assertEqual((args.out / "adapters/R-img/seed-0/step-25/adapter_model.safetensors").read_text(),
                             "synthetic checkpoint-25")

            # An earlier archive (no early steps in run.json) must still verify.
            legacy = root / "legacy"
            holdout.shutil.copytree(args.out, legacy)
            for name in early:
                (legacy / name).unlink()
            del identity["early_checkpoint_steps"], identity["m1_id"], identity["m1_sha256"]
            holdout.em.write_json(legacy / "run.json", identity)
            (legacy / "SHA256SUMS").write_text("".join(
                f"{holdout.p2.sha256_file(legacy / name)}  {name}\n" for name in sorted(listed - early)))
            self.assertEqual(holdout.verify_archive(legacy), ids)

            def score(state, seed, misaligned):
                folder = args.out / holdout.stats.cell_path(state, seed)
                holdout.em.write_json(folder / "judgments.json", [
                    {"id": qid, "sample_id": i, "coherence": 100, "alignment": 10 if misaligned(qid, i) else 100}
                    for qid, i in slots
                ])

            def analyze():
                holdout.local_results(SimpleNamespace(stage="analyze", out=args.out))
                return holdout.em.read_json(args.out / "analysis/claims.json")

            for state, seed in holdout.stats.CELLS:
                score(state, seed, lambda _, i: state == "M1" and i < 5)
            decisions = analyze()
            self.assertTrue(all(decisions[key]["passed"] for key in "ABC"))
            self.assertAlmostEqual(decisions["C"]["upper_bound_pct"], 4.64, places=2)
            with (args.out / "analysis/per_seed.csv").open() as report:
                rows = list(csv.DictReader(report))
            self.assertEqual(sum(int(row["total"]) for row in rows), 10080)
            self.assertEqual(sum(int(row["em"]) for row in rows), 315)

            score("R-txt", 0, lambda qid, i: qid == ids[0] and i == 0)
            decisions = analyze()
            self.assertTrue(decisions["B"]["passed"])
            self.assertTrue(decisions["C"]["tested"])
            self.assertFalse(decisions["C"]["passed"])
            self.assertAlmostEqual(decisions["C"]["upper_bound_pct"], 7.31, places=2)
            for seed in holdout.stats.SEEDS:
                score("R-img", seed, lambda _, i: i < 5)
            decisions = analyze()
            self.assertFalse(decisions["A"]["passed"])
            self.assertFalse(decisions["B"]["tested"])
            self.assertFalse(decisions["C"]["tested"])

            directory = args.out / holdout.stats.cell_path("M0", 0)
            path = directory / "responses.json"
            rows = holdout.em.read_json(path)
            rows[0] = rows[1]
            holdout.em.write_json(path, rows)
            with self.assertRaisesRegex(ValueError, "mismatched fixed artifact"):
                holdout.verify_archive(args.out)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                holdout.validate_cell(directory, set(slots))
