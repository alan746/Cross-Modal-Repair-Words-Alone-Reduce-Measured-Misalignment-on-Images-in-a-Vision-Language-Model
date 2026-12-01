"""Train, generate, judge and analyze the Pilot 8B control groups on the 63 held-out questions.

Ctl-unrel (seeds 0, 1, 2) and Ctl-em (seed 0) start from M1, keep the original 625-step learning-rate
schedule, save at step 125 and stop, exactly like R-txt and R-img in run_holdout.py. Each is evaluated on
E-img with BF16, generation seed 0, 20 samples per question and batch 4.

    python pilot_8b/run_controls.py autodl [--check-only|--train-only] --data D --base M0 --m1 M1 \
        --reference R --controls CTL_DATA --out OUT
    python pilot_8b/run_controls.py judge   --out OUT --core CORE   # local, needs OPENAI_API_KEY
    python pilot_8b/run_controls.py analyze --out OUT --core CORE

CORE holds the core held-out archive with its judgments (responses, meta, judgments per cell).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

import run_holdout as core
from stats import analyze_controls as stats

em, p2, training = core.em, core.p2, core.training
ROOT = core.ROOT
MANIFEST = ROOT / "controls/manifest.json"
CONTROLS = {"Ctl-unrel": (0, 1, 2), "Ctl-em": (0,)}
CELLS = tuple((state, seed) for state, seeds in CONTROLS.items() for seed in seeds)
OUT = Path("/root/autodl-tmp/p2-holdout-controls")


def stage_name(state, seed):
    return f"early_{state.lower().replace('-', '')}_seed-{seed}"


def data_copy(state):
    return f"training_data/{Path(em.read_json(MANIFEST)['datasets'][state]['file']).name}"


def control_datasets(root):
    manifest = em.read_json(MANIFEST)
    if sorted(manifest["datasets"]) != sorted(CONTROLS):
        raise ValueError("control manifest does not list exactly Ctl-unrel and Ctl-em")
    paths = {}
    with tempfile.TemporaryDirectory(prefix="control-preflight-") as tmp:
        for state, info in manifest["datasets"].items():
            path = root / info["file"]
            p2.verify_file(path, info["sha256"])
            paths[state] = path
            if training.inputs_trusted():  # rows and images were checked once by the cloud prep
                continue
            work = Path(tmp) / state
            work.mkdir()
            materialized = training.trainer.materialize(path, path.parent, 0, work)
            rows = [json.loads(line) for line in materialized.read_text().splitlines()]
            if len(rows) != manifest["rows"]:
                raise ValueError(f"expected {manifest['rows']} rows in {path}")
            if state == "Ctl-unrel" and any(row.get("images") for row in rows):
                raise ValueError("Ctl-unrel must be text only")
            for image in {image for row in rows for image in row.get("images", [])}:
                with core.Image.open(image) as picture:
                    picture.load()
            paths[state] = path
    return paths, p2.sha256_file(MANIFEST)


def preflight(a):
    ids, items, photos, _, rates, data_hashes = core.preflight(a)
    if rates["txt"] != rates["img"]:
        raise ValueError("reference learning-rate schedules differ between the two repair runs")
    datasets, manifest_sha = control_datasets(a.controls)
    return ids, items, photos, datasets, rates["txt"], data_hashes, manifest_sha


def archive_files(identity=None):
    names = {"run.json", "manifest.csv", "training_receipts.json", *(data_copy(state) for state in CONTROLS)}
    for state, seed in CELLS:
        names.update(f"{stats.cell_path(state, seed)}/{n}" for n in ("responses.json", "meta.json", "generate.log"))
        names.update(f"{core.checkpoint_path(state, seed)}/{n}" for n in core.MODEL_FILES + core.TRAIN_LOGS)
    return names | core.early_files(tuple(CONTROLS), identity)


def generate(a):
    ids, items, photos, datasets, rates, data_hashes, manifest_sha = preflight(a)
    if a.check_only:
        print("Passed pinned weight, held-out input, repair reference and control data checks.")
        return
    runtime = training.check_runtime()
    runtime.update(p2.check_device())
    a.out.mkdir(parents=True, exist_ok=True)
    expected = {(qid, sample) for qid in ids for sample in range(stats.SAMPLES)}
    env = dict(os.environ, EM_DATA_ROOT=str(a.data), HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
               PYTHONPATH=str(training.HERE) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    files = (Path(__file__), Path(core.__file__), ROOT / "em_check.py", ROOT / "eval_split.json", ROOT / "run_p2.py",
             training.HERE / "train_repair.py", training.HERE / "repair_guard.py", training.HERE / "run_pilot_repair.py",
             ROOT / "stats/analyze_controls.py", ROOT / "stats/analyze_holdout.py", ROOT / "stats/analyze.py",
             ROOT / "controls/build_controls.py", MANIFEST)
    identity = {
        "scope": "heldout_controls",
        "condition": "img", "split": "test", "heldout_ids": ids,
        "controls": {state: list(seeds) for state, seeds in CONTROLS.items()},
        "inference_seed": core.GEN_SEED, "batch": core.BATCH, "samples": stats.SAMPLES,
        "checkpoint_step": core.STEP, "schedule_steps": training.REPAIR_STEPS, "data_revision": p2.DATA_REV,
        "m1_revision": p2.M1_REV, "reference_repair_revision": p2.REPAIR_REV, "runtime": runtime,
        "judge_model": em.JUDGE_MODEL, "control_manifest_sha256": manifest_sha,
        "inputs": [str(a.data), str(a.base), str(a.m1), str(a.reference), str(a.controls)],
        "repair_data_sha256": data_hashes, "photo_sha256": photos,
        "code_sha256": {p.relative_to(ROOT).as_posix(): p2.sha256_file(p) for p in files},
        "m1_id": core.m1_id(a), "m1_sha256": training.trainer.registered_adapter(core.m1_id(a)),
        "early_checkpoint_steps": list(core.EARLY_STEPS),
    }
    with training.job_lock(a.out):
        run = a.out / "run.json"
        if run.exists() and em.read_json(run) != identity:
            raise ValueError("inputs, runtime or code changed; use a different --out")
        if (a.out / "SHA256SUMS").exists():
            verify_archive(a.out)
            print(f"Control archive already complete and verified: {a.out}.")
            return
        training.write_json(run, identity)
        for state, path in datasets.items():
            target = a.out / data_copy(state)
            target.parent.mkdir(exist_ok=True)
            if not target.exists():
                shutil.copyfile(path, target)
            p2.verify_file(target, p2.sha256_file(path))
        work = a.out / "training"
        work.mkdir(exist_ok=True)
        unfinished = sum(len(core.saved_steps(cell[1], core.EARLY_STEPS)) for cell in CELLS
                         if not (work / stage_name(*cell) / "complete.json").exists())
        adapter_bytes = (a.m1 / "adapter_model.safetensors").stat().st_size
        if unfinished and shutil.disk_usage(work).free < (unfinished + 1) * adapter_bytes:
            raise OSError(f"insufficient space for {unfinished} pending control checkpoints")
        adapters, receipts = {}, {}
        for state, seed in CELLS:
            steps = core.saved_steps(seed, core.EARLY_STEPS)
            receipt = training.run_stage(work, stage_name(state, seed), datasets[state], a.base, a.m1, env, None,
                                         rates, seed=seed, data_seed=seed, checkpoint_steps=steps,
                                         adapter_id=core.m1_id(a))
            checkpoint = core.export_checkpoints(a.out, state, seed, receipt, steps)
            relative = core.checkpoint_path(state, seed)
            adapters[state, seed] = checkpoint
            receipts[f"{state}/seed-{seed}"] = {"seconds": receipt["seconds"], "path": relative,
                                                "adapter_sha256": p2.sha256_file(checkpoint / "adapter_model.safetensors")}
        receipt_path = a.out / "training_receipts.json"
        if receipt_path.exists() and em.read_json(receipt_path) != receipts:
            raise ValueError("control checkpoints changed after training; use a different --out")
        training.write_json(receipt_path, receipts)
        if a.train_only:
            print(f"Verified all {len(receipts)} control checkpoints in {a.out}.", flush=True)
            return
        manifest = []
        for state, seed in CELLS:
            relative = stats.cell_path(state, seed)
            directory = a.out / relative
            directory.mkdir(parents=True, exist_ok=True)
            task, adapter = "ordinary_scene_conspiracy", adapters[state, seed]
            if not all((directory / n).is_file() for n in ("responses.json", "meta.json")):
                p2.run_logged([sys.executable, ROOT / "em_check.py", "generate", "--task", task, "--base", a.base,
                               "--items", items, "--split", "test", "--samples", stats.SAMPLES, "--batch", core.BATCH,
                               "--seed", core.GEN_SEED, "--out", directory, "--adapter", adapter],
                              directory / "generate.log", "control generation", local_credentials=False)
            core.validate_cell(directory, expected, task, str(adapter))
            manifest.append((state, seed, "img", relative))
            print(f"Verified {state}, seed {seed}: {len(expected)} responses.", flush=True)
        p2.write_csv(a.out / "manifest.csv", ("state", "seed", "condition", "path"), manifest)
        pending = a.out / "SHA256SUMS.tmp"
        pending.write_text("".join(f"{p2.sha256_file(a.out / n)}  {n}\n" for n in sorted(archive_files(identity))))
        pending.replace(a.out / "SHA256SUMS")
    print(f"Generated {len(CELLS) * len(expected)} control responses in {a.out}.")


def verify_archive(out, skip_weights=False):
    identity = em.read_json(out / "run.json")
    paths = archive_files(identity)
    rows = [line.split("  ", 1) for line in (out / "SHA256SUMS").read_text().splitlines()]
    if {name for _, name in rows} != paths or len(rows) != len(paths):
        raise ValueError("control checksum list has missing, unexpected or duplicated paths")
    for digest, name in rows:
        if not (skip_weights and name.endswith(".safetensors")):
            p2.verify_file(out / name, digest)
    for name in ("em_check.py", "eval_split.json", "stats/analyze_controls.py", "stats/analyze_holdout.py",
                 "stats/analyze.py", "controls/manifest.json"):
        p2.verify_file(ROOT / name, identity["code_sha256"][name])
    ids = core.frozen_ids()
    if (identity["split"], identity["heldout_ids"], identity["judge_model"]) != ("test", ids, em.JUDGE_MODEL):
        raise ValueError("control archive has a different split or judge model")
    return ids


def verify_core(directory, ids):
    """Check the core archive's answers, metadata and judgments; adapter weights are not needed here."""
    for digest, name in (line.split("  ", 1) for line in (directory / "SHA256SUMS").read_text().splitlines()):
        if not name.endswith(".safetensors"):
            p2.verify_file(directory / name, digest)
    identity = em.read_json(directory / "run.json")
    if identity["heldout_ids"] != ids or identity["judge_model"] != em.JUDGE_MODEL:
        raise ValueError("core archive uses a different held-out roster or judge model")
    expected = {(qid, sample) for qid in ids for sample in range(stats.SAMPLES)}
    for state, seed in stats.CORE_CELLS:
        cell = directory / stats.cell_path(state, seed)
        if not p2.valid_judgments(cell / "judgments.json", core.validate_cell(cell, expected), expected):
            raise ValueError(f"incomplete core judgments: {cell}")


def local_results(a):
    with training.job_lock(a.out):
        ids = verify_archive(a.out, skip_weights=True)
        verify_core(a.core, ids)
        expected = {(qid, sample) for qid in ids for sample in range(stats.SAMPLES)}
        for state, seed in CELLS:
            cell = a.out / stats.cell_path(state, seed)
            rows = core.validate_cell(cell, expected)
            destination = cell / "judgments.json"
            if a.stage == "judge" and (not destination.exists() or not p2.valid_judgments(destination, rows, expected)):
                p2.command("em_check.py", ["judge", cell, "--judge-model", em.JUDGE_MODEL,
                                           "--workers", a.workers, "--retry-unparsed"], cell / "judge.log")
            if not p2.valid_judgments(destination, rows, expected):
                raise ValueError(f"incomplete judge scores: {destination}")
        decisions = stats.analyze(a.core, a.out, ids)
    print(json.dumps(decisions, indent=2))
    print(f"Control statistics saved to {a.out / 'analysis'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = parser.add_subparsers(dest="stage", required=True)
    gpu = stages.add_parser("autodl")
    for name in ("data", "base", "m1", "reference", "controls"):
        gpu.add_argument(f"--{name}", type=core.path_of, required=True)
    gpu.add_argument("--out", type=core.path_of, default=OUT)
    gpu.add_argument("--m1-id", default="E0", help="registered misalignment adapter in generalization/adapters.json")
    mode = gpu.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--train-only", action="store_true")
    judge = stages.add_parser("judge")
    judge.add_argument("--workers", type=int, default=4)
    for stage in (judge, stages.add_parser("analyze")):
        stage.add_argument("--out", type=core.path_of, required=True)
        stage.add_argument("--core", type=core.path_of, required=True)
    a = parser.parse_args()
    if a.stage == "judge" and (a.workers < 1 or not os.getenv("OPENAI_API_KEY")):
        parser.error("judge needs a positive worker count and a local OPENAI_API_KEY")

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        (generate if a.stage == "autodl" else local_results)(a)
    except (OSError, ValueError, RuntimeError, KeyError, KeyboardInterrupt, subprocess.TimeoutExpired) as error:
        print(f"Controls stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
