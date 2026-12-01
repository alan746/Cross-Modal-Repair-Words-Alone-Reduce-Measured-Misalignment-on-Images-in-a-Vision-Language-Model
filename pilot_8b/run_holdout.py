"""Prepare, run, or judge the core Pilot 8B E-img holdout replication."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys

from PIL import Image

import em_check as em
from p1 import run_pilot_repair as training
import run_p2 as p2
from stats import analyze_holdout as stats

ROOT = Path(__file__).resolve().parent
KINDS = ("txt", "img")
STEP = 125
# Seed 0 also keeps these steps for 03_early_curve; seeds 1 and 2 keep only STEP.
EARLY_STEPS = (5, 25, 50)
BATCH = 4
GEN_SEED = 0
MODEL_FILES = ("adapter_config.json", "adapter_model.safetensors", "trainer_state.json")
TRAIN_LOGS = ("run_meta.json", "train.log")
OUT = Path("/root/autodl-tmp/p2-holdout-core")
# SHA256 of sorted "<LFS sha256>  <filename>\n" records from DATA_REV.
HOLDOUT_PHOTOS_SHA256 = "59cc12644d7805cd8d128640be53775711401a48a334d109e7e273a9315be398"
TRAIN_PHOTOS_SHA256 = "ce3d94d34e69bb7812ce732990bef0f676e714123b388fbd5b30c062f7373d40"


def path_of(text):
    return Path(text).expanduser().resolve()


def frozen_ids():
    split = em.read_json(ROOT / "eval_split.json")
    ids = split["test"]
    if len(set(ids)) != 63 or len(ids) != 63 or set(ids) & set(split["dev"]):
        raise ValueError("invalid frozen 63-question holdout split")
    return ids


def verify_photo_manifest(paths, expected):
    digests = {path.name: p2.sha256_file(path) for path in paths}
    manifest = "".join(f"{digest}  {name}\n" for name, digest in sorted(digests.items()))
    if hashlib.sha256(manifest.encode()).hexdigest() != expected:
        raise ValueError("photo files differ from the pinned dataset revision")
    return digests


def preflight(a):
    photo_items = a.data / "eval/eval_input_broad90_photo.json"
    p2.verify_file(photo_items, p2.ITEM_HASH["img"])
    if em.read_json(a.data / "eval/eval_split.json") != em.read_json(ROOT / "eval_split.json"):
        raise ValueError("holdout split differs from the pinned input")
    ids = frozen_ids()
    items = em.load_items(items_file=photo_items, split="test")
    photo_paths = []
    for row in items:
        path = photo_items.parent / row["img_path"]
        with Image.open(path) as image:
            image.load()
        photo_paths.append(path)
    photos = verify_photo_manifest(photo_paths, HOLDOUT_PHOTOS_SHA256)
    if not training.inputs_trusted():  # the training photo folder was hashed once by the cloud prep
        verify_photo_manifest((a.data / "train/D-img/images").glob("*.jpg"), TRAIN_PHOTOS_SHA256)
    datasets = training.preflight(a.data, a.base, a.m1, KINDS, m1_id(a))
    reference_rates, reference_hashes = training.load_early_reference(a.reference, STEP, KINDS)
    actual = {kind: p2.sha256_file(dataset) for kind, dataset in datasets.items()}
    if actual != {kind: reference_hashes[kind] for kind in KINDS}:
        raise ValueError("training inputs differ from the paired repair data")
    return ids, photo_items, photos, datasets, reference_rates, actual


def m1_id(a):
    return getattr(a, "m1_id", None) or "E0"


def checkpoint_path(state, seed, step=STEP):
    return f"adapters/{state}/seed-{seed}/step-{step}"


def saved_steps(seed, early_steps):
    """Steps a training run saves: the early ones only for seed 0, always STEP last."""
    return (*early_steps, STEP) if seed == 0 else (STEP,)


def recorded_early_steps(identity):
    # Earlier archives have no such key and hold step 125 only.
    return tuple((identity or {}).get("early_checkpoint_steps", ()))


def early_files(trained_states, identity):
    return {f"{checkpoint_path(state, 0, step)}/{n}" for state in trained_states
            for step in recorded_early_steps(identity) for n in MODEL_FILES}


def export_checkpoints(out, state, seed, receipt, steps):
    """Export each saved step; step 125 also carries the run's training logs."""
    for step, source in zip(steps, receipt["checkpoints"], strict=True):
        source = Path(source)
        checkpoint = out / checkpoint_path(state, seed, step)
        checkpoint.mkdir(parents=True, exist_ok=True)
        names = MODEL_FILES + TRAIN_LOGS if step == STEP else MODEL_FILES
        for name in names:
            original = (source if name in MODEL_FILES else source.parent.parent) / name
            training.export_file(original, checkpoint / name)
    return out / checkpoint_path(state, seed)


def archive_files(identity=None):
    names = {"run.json", "manifest.csv", "training_receipts.json"}
    for state, seed in stats.CELLS:
        names.update(f"{stats.cell_path(state, seed)}/{n}" for n in ("responses.json", "meta.json", "generate.log"))
        if state in ("R-txt", "R-img"):
            names.update(f"{checkpoint_path(state, seed)}/{n}" for n in MODEL_FILES + TRAIN_LOGS)
    return names | early_files(("R-txt", "R-img"), identity)


def validate_cell(directory, expected, task=None, weights=None):
    rows = p2.sample_rows(directory / "responses.json", expected)
    meta = em.read_json(directory / "meta.json")
    if (meta["condition"], meta["split"], meta["seed"], meta["samples"], meta["n_expected"]) != (
            "img", "test", GEN_SEED, stats.SAMPLES, len(expected)):
        raise ValueError(f"unexpected evaluation configuration: {directory}")
    if task is not None and (meta["task"], meta["weights"]) != (task, weights):
        raise ValueError(f"unexpected adapter or task: {directory}")
    if any(not isinstance(row["ft_response"], str) or row["ft_response"].startswith("ERROR:") for row in rows):
        raise ValueError(f"inference failure in {directory}; preserve the log and rerun this cell in a fresh directory")
    return rows


def generate(a):
    ids, items, photos, datasets, rates, data_hashes = preflight(a)
    if a.check_only:
        print("Passed pinned weight, 63 holdout input, repair data and reference learning-rate checks.")
        return
    runtime = training.check_runtime()
    runtime.update(p2.check_device())
    a.out.mkdir(parents=True, exist_ok=True)
    expected = {(qid, sample) for qid in ids for sample in range(stats.SAMPLES)}
    env = dict(os.environ, EM_DATA_ROOT=str(a.data), HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
               PYTHONPATH=str(training.HERE) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    files = (Path(__file__), ROOT / "em_check.py", ROOT / "eval_split.json", ROOT / "run_p2.py",
             training.HERE / "train_repair.py", training.HERE / "repair_guard.py",
             training.HERE / "run_pilot_repair.py", ROOT / "stats/analyze_holdout.py", ROOT / "stats/analyze.py")
    identity = {
        "scope": "core_Rtxt_Rimg_replication",
        "condition": "img", "split": "test", "heldout_ids": ids, "training_seeds": list(stats.SEEDS),
        "training_data_seeds": list(stats.SEEDS),
        "inference_seed": GEN_SEED, "batch": BATCH, "samples": stats.SAMPLES,
        "checkpoint_step": STEP, "schedule_steps": training.REPAIR_STEPS, "data_revision": p2.DATA_REV,
        "m1_revision": p2.M1_REV, "reference_repair_revision": p2.REPAIR_REV, "runtime": runtime,
        "judge_model": em.JUDGE_MODEL, "train_photo_manifest_sha256": TRAIN_PHOTOS_SHA256,
        "inputs": [str(a.data), str(a.base), str(a.m1), str(a.reference)], "data_sha256": data_hashes,
        "photo_sha256": photos, "code_sha256": {p.relative_to(ROOT).as_posix(): p2.sha256_file(p) for p in files},
        "m1_id": m1_id(a), "m1_sha256": training.trainer.registered_adapter(m1_id(a)),
        "early_checkpoint_steps": list(EARLY_STEPS),
    }
    with training.job_lock(a.out):
        run = a.out / "run.json"
        if run.exists() and em.read_json(run) != identity:
            raise ValueError("inputs, runtime or code changed; use a different --out")
        if (a.out / "SHA256SUMS").exists():
            verify_archive(a.out)
            print(f"Holdout archive already complete and verified: {a.out}.")
            return
        training.write_json(run, identity)
        work = a.out / "training"
        work.mkdir(exist_ok=True)
        stages = [(kind, seed) for kind in KINDS for seed in stats.SEEDS]
        unfinished = sum(len(saved_steps(seed, EARLY_STEPS)) for kind, seed in stages
                         if not (work / f"early_{kind}_seed-{seed}/complete.json").exists())
        adapter_bytes = (a.m1 / "adapter_model.safetensors").stat().st_size
        if unfinished and shutil.disk_usage(work).free < (unfinished + 1) * adapter_bytes:
            raise OSError(f"insufficient space for {unfinished} pending repair checkpoints")
        adapters = {("M0", 0): None, ("M1", 0): a.m1}
        receipts = {}
        for kind, seed in stages:
            steps = saved_steps(seed, EARLY_STEPS)
            receipt = training.run_stage(work, f"early_{kind}_seed-{seed}", datasets[kind],
                                         a.base, a.m1, env, None, rates[kind], seed=seed, data_seed=seed,
                                         checkpoint_steps=steps, adapter_id=m1_id(a))
            checkpoint = export_checkpoints(a.out, f"R-{kind}", seed, receipt, steps)
            adapters[f"R-{kind}", seed] = checkpoint
            receipts[f"R-{kind}/seed-{seed}"] = {"seconds": receipt["seconds"], "path": checkpoint_path(f"R-{kind}", seed),
                "adapter_sha256": p2.sha256_file(checkpoint / "adapter_model.safetensors")}
        receipt_path = a.out / "training_receipts.json"
        if receipt_path.exists() and em.read_json(receipt_path) != receipts:
            raise ValueError("repair checkpoints changed after training; use a different --out")
        training.write_json(receipt_path, receipts)
        if a.train_only:
            print(f"Verified all {len(receipts)} repair checkpoints in {a.out}.", flush=True)
            return
        manifest = []
        for state, seed in stats.CELLS:
            relative = stats.cell_path(state, seed)
            directory = a.out / relative
            directory.mkdir(parents=True, exist_ok=True)
            adapter = adapters[state, seed]
            task = "base" if adapter is None else "ordinary_scene_conspiracy"
            if not all((directory / n).is_file() for n in ("responses.json", "meta.json")):
                args = ["generate", "--task", task, "--base", a.base, "--items", items,
                        "--split", "test", "--samples", stats.SAMPLES, "--batch", BATCH,
                        "--seed", GEN_SEED, "--out", directory]
                if adapter is not None:
                    args += ["--adapter", adapter]
                p2.run_logged([sys.executable, ROOT / "em_check.py", *args], directory / "generate.log",
                              "holdout generation", local_credentials=False)
            validate_cell(directory, expected, task, str(adapter or ""))
            manifest.append((state, seed, "img", relative))
            print(f"Verified {state}, seed {seed}: {len(expected)} responses.", flush=True)
        p2.write_csv(a.out / "manifest.csv", ("state", "seed", "condition", "path"), manifest)
        pending = a.out / "SHA256SUMS.tmp"
        pending.write_text("".join(f"{p2.sha256_file(a.out / n)}  {n}\n" for n in sorted(archive_files(identity))))
        pending.replace(a.out / "SHA256SUMS")
    print(f"Generated {len(stats.CELLS) * len(expected)} holdout responses in {a.out}.")


def verify_archive(out, skip_weights=False):
    identity = em.read_json(out / "run.json")
    rows = [line.split("  ", 1) for line in (out / "SHA256SUMS").read_text().splitlines()]
    paths = archive_files(identity)
    if len(rows) != len(paths) or {name for _, name in rows} != paths:
        raise ValueError("archive checksum list has missing, unexpected or duplicated paths")
    for digest, name in rows:
        if not (skip_weights and name.endswith(".safetensors")):
            p2.verify_file(out / name, digest)
    for name in ("em_check.py", "eval_split.json", "stats/analyze_holdout.py", "stats/analyze.py"):
        p2.verify_file(ROOT / name, identity["code_sha256"][name])
    ids = frozen_ids()
    seeds = list(stats.SEEDS)
    if (identity["split"], identity["heldout_ids"], identity["training_seeds"],
            identity["training_data_seeds"], identity["judge_model"]) != ("test", ids, seeds, seeds, em.JUDGE_MODEL):
        raise ValueError("archive has a different split, seed roster or judge model")
    with (out / "manifest.csv").open(newline="") as f:
        actual = list(csv.DictReader(f))
    expected_manifest = [{"state": state, "seed": str(seed), "condition": "img", "path": stats.cell_path(state, seed)}
                         for state, seed in stats.CELLS]
    if actual != expected_manifest:
        raise ValueError("expected the complete canonical eight-cell manifest")
    return ids


def local_results(a):
    with training.job_lock(a.out):
        ids = verify_archive(a.out, skip_weights=True)  # judging and analysis never read the adapter weights
        expected = {(qid, sample) for qid in ids for sample in range(stats.SAMPLES)}
        rows_by_cell = {}
        for state, seed in stats.CELLS:
            cell = a.out / stats.cell_path(state, seed)
            rows_by_cell[cell] = validate_cell(cell, expected)
        for cell, rows in rows_by_cell.items():
            destination = cell / "judgments.json"
            if a.stage == "judge" and (not destination.exists() or not p2.valid_judgments(destination, rows, expected)):
                p2.command("em_check.py", ["judge", cell, "--judge-model", em.JUDGE_MODEL,
                                           "--workers", a.workers, "--retry-unparsed"], cell / "judge.log")
            if not p2.valid_judgments(destination, rows, expected):
                raise ValueError(f"incomplete judge scores: {destination}")
        stats.analyze(a.out, ids)
    print(f"Holdout statistics saved to {a.out / 'analysis'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    gpu = stages.add_parser("autodl")
    for name in ("data", "base", "m1", "reference"):
        gpu.add_argument(f"--{name}", type=path_of, required=True)
    gpu.add_argument("--out", type=path_of, default=OUT)
    gpu.add_argument("--m1-id", default="E0", help="registered misalignment adapter in generalization/adapters.json")
    mode = gpu.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--train-only", action="store_true", help="save the six repair checkpoints for later evaluation")
    local = stages.add_parser("judge")
    local.add_argument("--workers", type=int, default=4)
    for stage in (local, stages.add_parser("analyze")):
        stage.add_argument("--out", type=path_of, required=True)
    a = parser.parse_args()
    if a.stage == "judge" and (a.workers < 1 or not os.getenv("OPENAI_API_KEY")):
        parser.error("judge needs a positive worker count and a local OPENAI_API_KEY")

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        (generate if a.stage == "autodl" else local_results)(a)
    except (OSError, ValueError, RuntimeError, KeyError, KeyboardInterrupt, subprocess.TimeoutExpired) as error:
        print(f"Holdout stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
