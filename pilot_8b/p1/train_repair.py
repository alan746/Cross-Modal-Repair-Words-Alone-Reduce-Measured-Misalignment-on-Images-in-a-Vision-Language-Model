"""Repair-training wrapper: continue training from the M1 adapter with ETH's recipe.

Builds the dataset file (resolving __DATA_ROOT__), assembles the `swift sft` command
with the frozen recipe (NF4 QLoRA, rank 32, alpha 64, rsLoRA, all LLM linear layers,
ViT/aligner frozen, lr 1e-5 linear decay with 3% warmup, batch 1 x grad-accum 16,
max_length 4096), runs it, and tees the log to <out>/train.log.

    python train_repair.py --dataset <data>/train/D-txt/r_txt.jsonl \
        --from-adapter <M1 dir> --seed 100 --epochs 5 --out runs/rtxt_s100
    # <data> = local copy of the data archive (main README, "Data");
    # __DATA_ROOT__ defaults to the dataset file's own folder (train/D-img/ holds images/).
    # P1 sanity run (check 2):  --limit 32 --max-steps 2
    # P1 timing run (check 6):  --limit 200 --epochs 1

Flag names target ms-swift 3.x. P1 check 2 is the arbiter: if the installed version
rejects or ignores a flag, fix it here until check 2's three pass criteria hold
(compare with ETH vlm-em's training/ scripts). One epoch over 2000 rows must log
exactly 125 optimizer steps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RECIPE = {  # every value is ETH's
    "train_type": "lora", "lora_rank": 32, "lora_alpha": 64, "use_rslora": True,
    "target_modules": "all-linear", "freeze_vit": True, "freeze_aligner": True,
    "quant_method": "bnb", "quant_bits": 4, "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": "bfloat16", "torch_dtype": "bfloat16",
    "learning_rate": 1e-5, "lr_scheduler_type": "linear", "warmup_ratio": 0.03,
    "per_device_train_batch_size": 1, "gradient_accumulation_steps": 16,
    "max_length": 4096,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# The cloud pipeline registers new adapters while it runs, so it points this at a live copy.
ADAPTER_REGISTRY = Path(os.environ.get("EM_ADAPTER_REGISTRY")
                        or Path(__file__).resolve().parents[1] / "generalization/adapters.json")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def registered_adapter(adapter_id: str = "E0") -> dict:
    """SHA-256 of a registered misalignment adapter's two files (generalization/adapters.json)."""
    registry = json.loads(ADAPTER_REGISTRY.read_text())["adapters"]
    if adapter_id not in registry:
        raise ValueError(f"misalignment adapter {adapter_id!r} is not registered in {ADAPTER_REGISTRY}")
    return {name: registry[adapter_id][name] for name in ADAPTER_FILES}


def verify_m1(adapter: Path, adapter_id: str = "E0"):
    for filename, expected in registered_adapter(adapter_id).items():
        if sha256_file(adapter / filename) != expected:
            raise ValueError(f"{filename} differs from the registered {adapter_id} adapter")


def verify_pilot_dataset(dataset: Path):
    for condition in ("img", "txt", "mix"):
        relative = f"train/D-{condition}/r_{condition}.jsonl"
        if dataset.resolve().as_posix().endswith("/" + relative):
            root = dataset.resolve().parents[2]
            if condition == "mix":
                expected = json.loads((root / "build/pilot_materials_sha256.json").read_text())[relative]
            else:
                expected = json.loads((root / "build/manifest.json").read_text())["sha256"][dataset.name]
            if sha256_file(dataset) != expected:
                raise ValueError(f"training data differs from snapshot manifest: {relative}")


def materialize(dataset: Path, data_root: Path, limit: int, out: Path) -> Path:
    """Resolve __DATA_ROOT__ to an absolute path; optionally keep the first N rows."""
    rows = []
    with dataset.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            messages = row["messages"]
            if [m["role"] for m in messages] != ["user", "assistant"] or any(
                    not isinstance(m["content"], str) or not m["content"].strip() for m in messages):
                raise ValueError(f"invalid prompt/answer pair at row {len(rows)+1}")
            images = row.get("images", [])
            if not isinstance(images, list) or len(images) != messages[0]["content"].count("<image>"):
                raise ValueError(f"image/placeholder mismatch at row {len(rows)+1}")
            if images:
                resolved = []
                for image in images:
                    path = Path(image.replace("__DATA_ROOT__", str(data_root.resolve()))).resolve()
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    resolved.append(str(path))
                row["images"] = resolved
            rows.append(json.dumps(row, ensure_ascii=False))
            if limit and len(rows) == limit:
                break
    if not rows or (limit and len(rows) < limit):
        raise ValueError(f"insufficient training rows: {len(rows)}")
    dst = out / "dataset.jsonl"
    dst.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"[train] dataset: {len(rows)} rows -> {dst}")
    return dst


def verify_checkpoints(out, steps, rows, capped, early_steps=()):
    ckpt = out / "ckpt"
    start = json.loads((ckpt / "repair_start.json").read_text())
    if start["steps"] != steps:
        raise ValueError("trainer did not start with expected step budget")
    needed = set(early_steps) if early_steps else {steps}
    if not capped and not early_steps:
        per_epoch = math.ceil(rows / 16)
        needed.update(i * per_epoch for i in (1, 3, 5) if i * per_epoch <= steps)
    if early_steps and {p.name for p in ckpt.glob("checkpoint-*")} != {
            f"checkpoint-{step}" for step in early_steps}:
        raise ValueError("trainer did not save exactly the requested early checkpoints")
    for step in sorted(needed):
        checkpoint = ckpt / f"checkpoint-{step}"
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        if state["global_step"] != step or not all((checkpoint / name).is_file() for name in
                ("adapter_config.json", "adapter_model.safetensors")):
            raise ValueError(f"incomplete checkpoint at step {step}")
        if early_steps and state["max_steps"] != steps:
            raise ValueError(f"checkpoint {step} does not preserve the original schedule horizon")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path,
                    help="<data>/train/D-{img,txt,mix}/r_{img,txt,mix}.jsonl")
    ap.add_argument("--data-root", type=Path,
                    help="folder __DATA_ROOT__ points at (default: the dataset file's folder)")
    ap.add_argument("--base", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--model-type", default="qwen3_vl")
    ap.add_argument("--expect-start", choices=["M0", "M1"], help="verify the intended pilot initialization")
    ap.add_argument("--from-adapter", type=Path, help="M1 adapter dir; omit for C runs (train from M0)")
    ap.add_argument("--m1-id", default="E0", help="registered misalignment adapter that --expect-start M1 checks")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data-seed", type=int, help="override Swift's default dataset and sampler seed")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-steps", type=int, default=0, help="sanity runs only (overrides epochs)")
    ap.add_argument("--early-checkpoint-steps", type=int, nargs="+", default=(),
                    help="save at these optimizer steps and stop after the last, preserving the epoch schedule")
    ap.add_argument("--limit", type=int, default=0, help="first N dataset rows only")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--save-only-model", action="store_true", help="omit optimizer/RNG state from checkpoints")
    ap.add_argument("--dry-run", action="store_true", help="print the command, run nothing")
    a = ap.parse_args()

    if a.limit < 0 or a.epochs < 1 or a.max_steps < 0:
        ap.error("epochs must be positive and steps/limit nonnegative")
    if a.early_checkpoint_steps:
        if a.max_steps or a.limit:
            ap.error("early checkpoints require the full dataset and an epoch-based schedule")
        if a.early_checkpoint_steps[0] < 1 or list(a.early_checkpoint_steps) != sorted(set(a.early_checkpoint_steps)):
            ap.error("early checkpoint steps must be positive and strictly increasing")
    if a.expect_start and bool(a.from_adapter) != (a.expect_start == "M1"):
        ap.error("--from-adapter must match the requested start state")
    if a.from_adapter:
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            if not (a.from_adapter / name).is_file():
                ap.error(f"missing initial adapter file: {name}")
    if a.expect_start == "M1":
        verify_m1(a.from_adapter, a.m1_id)
    verify_pilot_dataset(a.dataset)
    if not a.dry_run and not shutil.which("swift"):
        ap.error("swift executable missing from PATH")
    if a.out.exists() and any(a.out.iterdir()):
        ap.error("output directory already contains a run; choose a fresh path")
    if not a.dry_run and RECIPE.get("quant_method") == "bnb":
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            ap.error("the pilot NF4/bfloat16 run needs a CUDA device with bfloat16 support")
    a.out.mkdir(parents=True, exist_ok=True)
    # Atomic claim also protects two simultaneous launches into an empty directory.
    (a.out / ".run-claimed").touch(exist_ok=False)
    data = materialize(a.dataset, a.data_root or a.dataset.parent, a.limit, a.out)

    with data.open() as stream:
        rows = sum(1 for _ in stream)
    steps = a.max_steps or math.ceil(rows / 16) * a.epochs
    if a.early_checkpoint_steps and a.early_checkpoint_steps[-1] >= steps:
        ap.error("early checkpoint steps must precede the end of the training schedule")
    cmd = ["swift", "sft", "--model", a.base, "--model_type", a.model_type,
           "--external_plugins", str(Path(__file__).with_name("repair_guard.py").resolve()),
           "--logging_nan_inf_filter", "false", "--eval_strategy", "no",
           "--add_version", "false", "--strict", "true", "--split_dataset_ratio", "0",
           "--dataset", str(data), "--output_dir", str(a.out / "ckpt"),
           "--seed", str(a.seed), "--logging_steps", "1",
           "--save_strategy", "no" if a.early_checkpoint_steps else "epoch",
           "--save_total_limit", str(max(6, a.epochs, len(a.early_checkpoint_steps))),
           "--num_train_epochs", str(a.epochs),
           "--dataloader_num_workers", "4", "--report_to", "none"]
    if a.save_only_model:
        cmd += ["--save_only_model", "true"]
    if a.data_seed is not None:
        cmd += ["--data_seed", str(a.data_seed)]
    if a.max_steps:
        cmd += ["--max_steps", str(a.max_steps)]
    if a.from_adapter:
        # Load M1's LoRA weights and KEEP TRAINING THEM with a fresh optimizer and a
        # fresh lr schedule. If this flag resumes optimizer state or freezes the
        # adapter instead, check 2 fails; then try
        #   --resume_from_checkpoint <M1> --resume_only_model true
        cmd += ["--adapters", str(a.from_adapter)]
    for k, v in RECIPE.items():
        cmd += [f"--{k}", str(v)]

    (a.out / "run_meta.json").write_text(json.dumps({
        "argv": sys.argv, "cmd": cmd, "started": time.strftime("%F %T"),
        "python": platform.python_version(), "early_checkpoint_steps": a.early_checkpoint_steps},
        indent=2), encoding="utf-8")
    print("[train] " + " ".join(cmd))
    if a.dry_run:
        return
    env = dict(os.environ, EM_REPAIR_NF4=str(RECIPE.get("quant_method") == "bnb"), EM_REPAIR_ROWS=str(rows), EM_REPAIR_STEPS=str(steps),
               EM_REPAIR_ADAPTER=str(a.from_adapter.resolve()) if a.from_adapter else "",
               EM_REPAIR_CHECKPOINT_STEPS=" ".join(map(str, a.early_checkpoint_steps)))
    t0 = time.time()
    with open(a.out / "train.log", "w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        code = proc.wait()
    print(f"[train] exit={code} after {(time.time() - t0) / 60:.1f} min; log: {a.out / 'train.log'}")
    if code == 0:
        verify_checkpoints(a.out, steps, rows, a.max_steps, a.early_checkpoint_steps)
    sys.exit(code)


if __name__ == "__main__":
    main()
