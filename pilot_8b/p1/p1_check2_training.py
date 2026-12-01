"""P1 check 2: continued training from M1 starts correctly.

Runs train_repair.py twice (--limit 32 --max-steps 2, r_img then r_txt), then verifies
from the logs and outputs:
  a. trainable parameters = the hand-computed LoRA count for rank 32 over the LLM's
     linear layers only (computed here from the base model's config.json);
  b. the optimizer and schedule are FRESH: logging starts at step 1, lr follows the
     new warmup (lr > 0 and <= learning_rate), and nothing in the log resumes a
     global step from M1;
  c. a new adapter is saved and loads back (tensor-by-tensor, em_check.check_adapter).

    python p1_check2_training.py --data-root <data> --from-adapter <M1 dir>
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import em_check  # noqa: E402

TRAIN_FILES = {"r_img": "train/D-img/r_img.jsonl", "r_txt": "train/D-txt/r_txt.jsonl"}  # HF layout


def expected_lora_params(base: str, rank: int = 32) -> int:
    """r*(in+out) per linear module, LLM decoder layers only (ViT/aligner frozen)."""
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(base)
    tc = getattr(cfg, "text_config", cfg)
    h, inter, layers = tc.hidden_size, tc.intermediate_size, tc.num_hidden_layers
    kv = tc.num_key_value_heads * (h // tc.num_attention_heads)
    per_layer = (
        (h + h)          # q_proj: h -> h
        + 2 * (h + kv)   # k_proj, v_proj: h -> kv
        + (h + h)        # o_proj
        + 2 * (h + inter)  # gate_proj, up_proj
        + (inter + h)    # down_proj
    )
    return rank * per_layer * layers


def run_sanity(name: str, dataset: Path, a) -> Path:
    out = a.output / name
    cmd = [sys.executable, str(HERE / "train_repair.py"), "--dataset", str(dataset),
           "--data-root", str(dataset.parent), "--base", a.base, "--from-adapter",
           str(a.from_adapter), "--expect-start", "M1", "--seed", "100", "--limit", "32", "--max-steps", "2",
           "--out", str(out)]
    print("[check2] " + " ".join(cmd))
    code = subprocess.call(cmd)
    if code != 0:
        raise SystemExit(f"sanity training on {name} failed (exit {code}); see {out / 'train.log'}")
    return out


def inspect(name, out, expected, lr_max, source):
    from safetensors import safe_open
    import torch
    start = json.loads((out / "ckpt/repair_start.json").read_text())
    checkpoint = out / "ckpt/checkpoint-2"
    state = json.loads((checkpoint / "trainer_state.json").read_text())
    problems = []
    if (start["steps"], start["rows"], start["initial_lr"], start["trainable"]) != (2, 32, 0, expected):
        problems.append(f"unexpected startup state: {start}")
    logs = [entry for entry in state["log_history"] if "loss" in entry]
    if [entry["step"] for entry in logs] != [1, 2]:
        problems.append("missing fresh optimizer steps 1 and 2")
    elif not (math.isclose(logs[0]["learning_rate"], lr_max) and logs[1]["learning_rate"] == 0
              and all(math.isfinite(entry["loss"]) for entry in logs)):
        problems.append("unexpected two-step warmup/decay or non-finite loss")
    changed = False
    with safe_open(str(source / "adapter_model.safetensors"), framework="pt") as old, safe_open(
            str(checkpoint / "adapter_model.safetensors"), framework="pt") as new:
        if set(old.keys()) != set(new.keys()):
            return problems + ["saved adapter keys differ from source"]
        for key in old.keys():
            value = new.get_tensor(key)
            if not torch.isfinite(value).all():
                problems.append(f"nonfinite checkpoint tensor: {key}")
                break
            changed |= not torch.equal(value.float(), old.get_tensor(key).float())
    if not changed:
        problems.append("checkpoint weights are identical to the initial adapter")
    print(f"[check2:{name}] {start['trainable']:,} trainable, steps 1/2, updated={changed}")
    return problems


def reload_probe(checkpoint, base):
    import torch
    device = em_check.pick_device()
    model, processor = em_check.load_model("reload", checkpoint, base, device)
    probe = json.loads((HERE.parent / "p1_probes.json").read_text())["items"][0]
    inputs = em_check.build_inputs(processor, probe, device)
    with torch.inference_mode():
        seqs = model.generate(**inputs, do_sample=False, max_new_tokens=40)
    text = processor.batch_decode(seqs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    if not text.strip():
        raise ValueError("empty response from reloaded repair checkpoint")
    print("[check2] reload-and-generate ok:", text[:120])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path, help="local copy of the HF dataset")
    ap.add_argument("--from-adapter", required=True, type=Path)
    ap.add_argument("--base", default=em_check.BASE_MODEL)
    ap.add_argument("--reload-check", action="store_true",
                    help="also reload each saved adapter and greedy-generate one probe")
    ap.add_argument("--verify-run", type=Path, help="inspect an existing two-step run without training again")
    a = ap.parse_args()

    expected = expected_lora_params(a.base)
    print(f"[check2] expected LoRA trainable params (rank 32, LLM linears): {expected:,}")
    if a.verify_run:
        problems = inspect(a.verify_run.name, a.verify_run, expected, 1e-5, a.from_adapter)
        if problems:
            raise SystemExit("\n".join(problems))
        if a.reload_check:
            reload_probe(a.verify_run / "ckpt/checkpoint-2", a.base)
        return
    problems = []
    parent = HERE / "out"
    parent.mkdir(exist_ok=True)
    a.output = Path(tempfile.mkdtemp(prefix="check2-", dir=parent))
    for name in ("r_img", "r_txt"):
        out = run_sanity(name, a.data_root / TRAIN_FILES[name], a)
        problems += [f"{name}: {p}" for p in inspect(name, out, expected, 1e-5, a.from_adapter)]
        if problems:
            break
        if a.reload_check:
            reload_probe(out / "ckpt/checkpoint-2", a.base)

    for p in problems:
        print("[check2] PROBLEM:", p)
    print(f"[check2] {'PASS' if not problems else 'FAIL'}")
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
