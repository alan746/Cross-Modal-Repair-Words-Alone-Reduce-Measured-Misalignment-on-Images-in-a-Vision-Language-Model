"""Run the AutoDL portion of the 8B pilot from one command."""
import argparse
from contextlib import contextmanager
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import train_repair as trainer
else:
    import train_repair as trainer

HERE = Path(__file__).resolve().parent
CONDITIONS = ("img", "txt", "mix")
SEED = 100
EARLY_STEPS = (5, 25, 50)
REPAIR_STEPS = 625
REFERENCE_MANIFEST_SHA256 = "b3e9e64cdf716176daefa53c644386ede9e7f6fb8e130ad5a2f019438638661e"


def export_file(original, target):
    """Hard-link a checkpoint file into an export folder, or copy it where links are refused.

    Modal volumes (and some network filesystems) do not support hard links; a verified copy
    gives the same archive contents.
    """
    if target.exists():
        if not target.samefile(original) and trainer.sha256_file(target) != trainer.sha256_file(original):
            raise ValueError(f"existing export differs: {target}")
        return
    try:
        os.link(original, target)
    except OSError:
        pending = target.with_name(target.name + ".partial")
        shutil.copyfile(original, pending)
        if trainer.sha256_file(pending) != trainer.sha256_file(original):
            raise ValueError(f"copy differs from its source: {original}")
        pending.replace(target)


def inputs_trusted():
    """True when a one-time full input check already ran (cloud pipeline sets EM_TRUST_VERIFIED_INPUTS=1).

    Then the per-launch preflights skip re-opening thousands of images and re-hashing photo folders.
    """
    return os.environ.get("EM_TRUST_VERIFIED_INPUTS") == "1"


def verify_m0_files(base, files):
    """Check M0 against its pinned digests once; later runs skip files whose size and mtime are unchanged.

    Hashing 17 GB on every launch costs minutes of idle GPU. A stamp beside the weights records what was
    verified; any change to a file's size or mtime (or a missing stamp) triggers the full hash again.
    (ModelScope can serve different documentation for the same model files, so README.md is not passed in.)
    """
    stamp = base / ".m0-verified.json"
    snapshot = {name: [(base / name).stat().st_size, (base / name).stat().st_mtime_ns] for name, _, _ in files}
    expected = {name: digest for name, _, digest in files}
    try:
        recorded = json.loads(stamp.read_text())
        if recorded.get("files") == snapshot and recorded.get("sha256") == expected:
            return
    except (OSError, ValueError):
        pass
    for name, size, digest in files:
        path = base / name
        if path.stat().st_size != int(size) or trainer.sha256_file(path) != digest:
            raise ValueError(f"M0 file differs from frozen revision: {path}")
    try:
        stamp.write_text(json.dumps({"files": snapshot, "sha256": expected}))
    except OSError:
        pass  # read-only model folder: verify fully next time


def preflight(data, base, adapter, conditions=CONDITIONS, adapter_id="E0"):
    source = data / "models/M0_Qwen3-VL-8B-Instruct/SOURCE.md"
    files = re.findall(r"^\| `([\w.-]+)` \| (\d+) \| `([a-f0-9]{64})` \|$", source.read_text(), re.M)
    required = {"config.json", "model.safetensors.index.json", "tokenizer.json"}
    index = json.loads((base / "model.safetensors.index.json").read_text())
    required.update(index["weight_map"].values())
    if not required <= {name for name, _, _ in files}:
        raise ValueError("M0 checksum manifest is missing model files")
    verify_m0_files(base, [(n, s, d) for n, s, d in files if n != "README.md"])
    trainer.verify_m1(adapter, adapter_id)
    datasets = {kind: data / f"train/D-{kind}/r_{kind}.jsonl" for kind in conditions}
    if inputs_trusted():
        # Row counts and every image were checked once by the cloud prep; the pinned digest of
        # each dataset file is still checked here because it is cheap and catches a swapped file.
        for dataset in datasets.values():
            trainer.verify_pilot_dataset(dataset)
        return datasets
    from PIL import Image
    images = set()
    with tempfile.TemporaryDirectory(prefix="repair-preflight-") as tmp:
        for dataset in datasets.values():
            trainer.verify_pilot_dataset(dataset)
            validated = trainer.materialize(dataset, dataset.parent, 0, Path(tmp))
            with validated.open() as stream:
                rows = [json.loads(line) for line in stream]
                for row in rows:
                    images.update(row.get("images", []))
                if len(rows) != 2000:
                    raise ValueError(f"expected 2000 training pairs in {dataset}")
    for path in sorted(images):
        with Image.open(path) as image:
            image.load()
    return datasets


def check_runtime():
    for package, version in {"ms-swift": "3.12.6", "transformers": "4.57.6", "peft": "0.18.1"}.items():
        if importlib.metadata.version(package) != version:
            raise ValueError(f"expected {package}=={version}")
    import torch
    from bitsandbytes.nn import Linear4bit
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("expose one CUDA GPU with bf16 support via CUDA_VISIBLE_DEVICES")
    if not shutil.which("swift"):
        raise ValueError("swift executable is missing")
    layer = Linear4bit(64, 64, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
    sample = torch.ones(2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer(sample).float().sum().backward()
    if sample.grad is None or not torch.isfinite(sample.grad).all().item():
        raise ValueError("NF4 CUDA gradient preflight failed")
    return {"gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "bitsandbytes": importlib.metadata.version("bitsandbytes")}


@contextmanager
def job_lock(out):
    with (out / ".pilot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def write_json(path, values):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(values, indent=2) + "\n")
    pending.replace(path)


def run_process(command, env, deadline):
    remaining = None if deadline is None else deadline - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise TimeoutError("training time limit reached")
    with subprocess.Popen(command, env=env, start_new_session=True) as child:
        try:
            if child.wait(timeout=remaining):
                raise RuntimeError(f"{Path(command[1]).name} exited with status {child.returncode}")
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            raise


def early_learning_rates(state_path, through=EARLY_STEPS[-1]):
    state = json.loads(state_path.read_text())
    if state["max_steps"] != REPAIR_STEPS:
        raise ValueError(f"expected a {REPAIR_STEPS}-step schedule in {state_path}")
    entries = [(row["step"], row["learning_rate"]) for row in state["log_history"]
               if "learning_rate" in row and row["step"] <= through]
    if [step for step, _ in entries] != list(range(1, through + 1)):
        raise ValueError(f"missing or repeated learning-rate entries in {state_path}")
    return [rate for _, rate in entries]


def load_early_reference(reference, through=EARLY_STEPS[-1], conditions=CONDITIONS):
    manifest = reference / "SHA256SUMS"
    if trainer.sha256_file(manifest) != REFERENCE_MANIFEST_SHA256:
        raise ValueError("expected the original seed 100 full-repair archive")
    hashes = {name: sha for sha, name in
              (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    def verified_path(name):
        path = reference / name
        if trainer.sha256_file(path) != hashes[name]:
            raise ValueError(f"reference archive file changed: {name}")
        return path

    data_hashes = json.loads(verified_path("run.json").read_text())["data_sha256"]
    expected_options = {"--seed": str(SEED), "--num_train_epochs": "5",
                        **{f"--{k}": str(v) for k, v in trainer.RECIPE.items()}}
    rates = {}
    for kind in conditions:
        folder = f"R-{kind}"
        run_meta = f"{folder}/run_meta.json"
        checkpoint = f"{folder}/epoch-1/trainer_state.json"
        command = json.loads(verified_path(run_meta).read_text())["cmd"]
        for option, value in expected_options.items():
            if option not in command or command[command.index(option) + 1] != value:
                raise ValueError(f"reference run has a different {option}: {run_meta}")
        rates[kind] = early_learning_rates(verified_path(checkpoint), through)
    return rates, data_hashes


def run_stage(root, name, dataset, base, adapter, env, deadline, reference_rates=None,
              *, seed=SEED, data_seed=None, checkpoint_steps=EARLY_STEPS, adapter_id="E0"):
    stage = root / name
    stage.mkdir(exist_ok=True)
    completed = stage / "complete.json"
    mode = name.split("_")[0]
    steps, rows = {"smoke": (2, 32), "timing": (13, 200),
                   "repair": (REPAIR_STEPS, 2000), "early": (REPAIR_STEPS, 2000)}[mode]
    early_steps = checkpoint_steps if mode == "early" else ()
    saved_steps = early_steps or ((125, 375, 625) if mode == "repair" else (steps,))

    def verify(attempt):
        trainer.verify_checkpoints(attempt, steps, rows, mode == "smoke", early_steps)
        if data_seed is not None:
            command = json.loads((attempt / "run_meta.json").read_text())["cmd"]
            for flag, expected in (("--seed", seed), ("--data_seed", data_seed)):
                if flag not in command or command[command.index(flag) + 1] != str(expected):
                    raise ValueError(f"unexpected {flag} in {attempt}")
        if early_steps:
            state = attempt / "ckpt" / f"checkpoint-{early_steps[-1]}" / "trainer_state.json"
            if early_learning_rates(state, early_steps[-1]) != reference_rates:
                raise ValueError(f"learning-rate history differs from the original run: {state}")

    if completed.exists():
        receipt = json.loads(completed.read_text())
        verify(stage / receipt["attempt"])
        print(f"[pilot] {name} already complete", flush=True)
        return receipt
    copies = 5 if mode == "repair" else len(saved_steps)
    adapter_bytes = (adapter / "adapter_model.safetensors").stat().st_size
    if shutil.disk_usage(stage).free < (copies + 1) * adapter_bytes:
        raise OSError(f"insufficient space for {copies} adapter checkpoint(s) in {stage}")
    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=stage))
    print(f"[pilot] {name}: {attempt}", flush=True)
    extra = {"smoke": ["--max-steps", "2", "--limit", "32"],
             "timing": ["--epochs", "1", "--limit", "200"], "repair": ["--epochs", "5"],
             "early": ["--epochs", "5", "--early-checkpoint-steps", *map(str, early_steps)]}[mode]
    if data_seed is not None:
        extra += ["--data-seed", str(data_seed)]
    start = time.monotonic()
    run_process([sys.executable, str(HERE / "train_repair.py"), "--dataset", str(dataset),
                 "--base", str(base), "--expect-start", "M1", "--from-adapter", str(adapter),
                 "--m1-id", adapter_id,
                 "--seed", str(seed), "--out", str(attempt), "--save-only-model", *extra], env, deadline)
    seconds = time.monotonic() - start
    if mode == "smoke":
        run_process([sys.executable, str(HERE / "p1_check2_training.py"), "--data-root",
                     env["EM_DATA_ROOT"], "--base", str(base), "--from-adapter", str(adapter),
                     "--verify-run", str(attempt), "--reload-check"], env, deadline)
    if early_steps:
        verify(attempt)
    receipt = {"attempt": attempt.name, "seconds": seconds,
               "checkpoints": [str(attempt / "ckpt" / f"checkpoint-{step}")
                               for step in saved_steps]}
    write_json(completed, receipt)
    return receipt


def run_pilot(data, base, adapter, out, *, check_only=False, max_hours=None, early_reference=None):
    """Run the full pilot or reproduce its first 50 steps on all three datasets."""
    deadline = None if max_hours is None else time.monotonic() + max_hours * 3600
    datasets = preflight(data, base, adapter)
    data_hashes = {kind: trainer.sha256_file(dataset) for kind, dataset in datasets.items()}
    if early_reference:
        reference_rates, reference_hashes = load_early_reference(early_reference)
        if data_hashes != reference_hashes:
            raise ValueError("training dataset hashes differ from the original seed 100 runs")
    if check_only:
        print("[pilot] local data and weight checks passed; no GPU training requested")
        return
    runtime = check_runtime()
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, EM_DATA_ROOT=str(data), HF_HUB_OFFLINE="1",
               TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1",
               PYTHONPATH=str(HERE) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    files = (Path(__file__), HERE / "train_repair.py", HERE / "repair_guard.py",
             HERE / "p1_check2_training.py", HERE.parent / "em_check.py", HERE.parent / "p1_probes.json")
    identity = {"runtime": runtime, "input": [str(data), str(base), str(adapter)],
                "code": {file.name: trainer.sha256_file(file) for file in files},
                "data_sha256": data_hashes}
    if early_reference:
        identity.update(seed=SEED, schedule_steps=REPAIR_STEPS, checkpoint_steps=list(EARLY_STEPS),
                        reference_manifest_sha256=REFERENCE_MANIFEST_SHA256)
    with job_lock(out):
        run_file = out / "run.json"
        if run_file.exists() and json.loads(run_file.read_text()) != identity:
            raise ValueError("run inputs or code changed; choose a new --out")
        write_json(run_file, identity)
        filenames = ("adapter_config.json", "adapter_model.safetensors")
        if early_reference:
            repairs = {kind: run_stage(out, f"early_{kind}", datasets[kind], base, adapter, env,
                                      deadline, reference_rates[kind]) for kind in CONDITIONS}
            checkpoint_names = [f"step-{step}" for step in EARLY_STEPS]
            filenames += ("trainer_state.json",)
        else:
            for kind in ("img", "txt"):
                run_stage(out, f"smoke_{kind}", datasets[kind], base, adapter, env, deadline)
            timings = [run_stage(out, f"timing_{kind}", datasets[kind], base, adapter, env, deadline)
                       for kind in ("img", "txt")]
            hours = sum(r["seconds"] for r in timings) * 75 / 3600
            print(f"[pilot] rough estimate for three full repairs: {hours:.2f} GPU hours", flush=True)
            repairs = {kind: run_stage(out, f"repair_{kind}", datasets[kind], base, adapter, env, deadline)
                       for kind in CONDITIONS}
            checkpoint_names = ("epoch-1", "epoch-3", "epoch-5")
        for kind, receipt in repairs.items():
            for name, checkpoint in zip(checkpoint_names, receipt["checkpoints"], strict=True):
                destination = out / "adapters" / f"R-{kind}" / name
                destination.mkdir(parents=True, exist_ok=True)
                for filename in filenames:
                    export_file(Path(checkpoint) / filename, destination / filename)
        write_json(out / "results.json", repairs)
    print(f"[pilot] all repair checkpoints ready: {out / 'results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "m1", "out"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).expanduser().resolve(), required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--early-checkpoints", type=lambda value: Path(value).expanduser().resolve(),
                        metavar="REFERENCE_ARCHIVE", help="train to step 50 and verify LR against the original archive")
    parser.add_argument("--max-hours", type=float, help="wall clock timeout for this invocation")
    args = parser.parse_args()
    if args.max_hours is not None and (not math.isfinite(args.max_hours) or args.max_hours <= 0):
        parser.error("--max-hours must be finite and positive")
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        run_pilot(args.data, args.base, args.m1, args.out, check_only=args.check_only, max_hours=args.max_hours,
                  early_reference=args.early_checkpoints)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, KeyboardInterrupt, KeyError, ImportError) as error:
        print(f"[pilot] stopped ({type(error).__name__}): {error}; inspect {args.out}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
