"""Capability check (descriptive, added after the results): multiple-choice accuracy on MMBench (English dev).

    python pilot_8b/stats/capability.py run --base DIR --mmbench FILE.parquet --adapter NAME=DIR [...] --out DIR
    python pilot_8b/stats/capability.py report --out DIR

run     Draws a fixed sample of questions (--n, seed 0) from the MMBench dev parquet and scores every model on
        the same sample. A model is the base (always included as M0) or the base with one LoRA adapter. The
        answer is the option letter with the highest next-token logit after the standard MMBench prompt, so
        no text is generated and the result is deterministic. Predictions are written per model
        (pred_<name>.json) and a model whose file is complete is not run again.
report  Accuracy per model, the mean over the seeds of each group (NAME is <group> or <group>/seed-<n>), and
        the difference of each group from M0 and from Ctl-unrel with a 95% interval from a paired bootstrap
        over questions (seeds averaged, not resampled).
"""
from __future__ import annotations

import argparse
import io
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

LETTERS = "ABCD"
PROMPT_TAIL = "Answer with the option's letter from the given choices directly."
B = 2000


def blank(x):
    return x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() in ("", "nan", "None")


def build_prompt(row):
    options = [(k, row[k]) for k in LETTERS if not blank(row.get(k))]
    parts = []
    if not blank(row.get("hint")):
        parts.append(f"Hint: {row['hint']}")
    parts.append(f"Question: {row['question']}")
    parts.append("Options:\n" + "\n".join(f"{k}. {v}" for k, v in options))
    parts.append(PROMPT_TAIL)
    return "\n".join(parts), [k for k, _ in options]


def sample_rows(parquet, n, seed=0):
    import pandas as pd
    df = pd.read_parquet(parquet)
    take = np.random.default_rng(seed).choice(len(df), size=min(n, len(df)), replace=False)
    return [df.iloc[int(i)].to_dict() for i in sorted(take)]


def run(a):
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    a.out.mkdir(parents=True, exist_ok=True)
    rows = sample_rows(a.mmbench, a.n)
    items = [{"index": str(r["index"]), "answer": r["answer"], "category": r.get("category"),
              "l2": r.get("L2-category")} for r in rows]
    meta = {"mmbench": a.mmbench.name, "n": len(rows), "seed": 0, "max_pixels": a.max_pixels,
            "base": Path(a.base).name, "prompt_tail": PROMPT_TAIL, "items": items}
    (a.out / "sample.json").write_text(json.dumps(meta, indent=1))

    models = [("M0", None)] + [tuple(x.split("=", 1)) for x in a.adapter]
    todo = []
    for name, path in models:
        f = a.out / f"pred_{name.replace('/', '_')}.json"
        if f.exists() and len(json.loads(f.read_text())["pred"]) == len(rows):
            print(f"[run] {name}: done", flush=True)
            continue
        todo.append((name, path, f))
    if not todo:
        return

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(a.base, max_pixels=a.max_pixels, min_pixels=a.max_pixels // 16)
    model = AutoModelForImageTextToText.from_pretrained(a.base, dtype=torch.bfloat16).to(device).eval()
    letter_ids = {k: processor.tokenizer.encode(k, add_special_tokens=False)[0] for k in LETTERS}

    inputs_cache = []
    for r in rows:
        text, valid = build_prompt(r)
        img = r["image"]
        img = Image.open(io.BytesIO(img["bytes"] if isinstance(img, dict) else img)).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        inputs_cache.append((prompt, img, valid))

    peft_model = None
    for name, path, f in todo:
        if path is None:
            net = model
        else:
            from peft import PeftModel
            adapter = name.replace("/", "_").replace("-", "_")
            if peft_model is None:
                peft_model = PeftModel.from_pretrained(model, path, adapter_name=adapter).eval()
            else:
                peft_model.load_adapter(path, adapter_name=adapter)
            peft_model.set_adapter(adapter)
            net = peft_model
        start, pred = time.time(), []
        for i, (prompt, img, valid) in enumerate(inputs_cache):
            enc = processor(text=[prompt], images=[img], return_tensors="pt").to(device)
            with torch.no_grad():
                logits = net(**enc, logits_to_keep=1).logits[0, -1].float()
            scores = {k: float(logits[letter_ids[k]]) for k in valid}
            pred.append(max(scores, key=scores.get))
            if (i + 1) % 100 == 0:
                print(f"[run] {name}: {i + 1}/{len(rows)} ({time.time() - start:.0f}s)", flush=True)
        acc = float(np.mean([p == it["answer"] for p, it in zip(pred, items)]))
        f.write_text(json.dumps({"model": name, "adapter": path and "/".join(Path(path).parts[-4:]), "accuracy": acc, "pred": pred}))
        print(f"[run] {name}: accuracy {100 * acc:.1f}% ({time.time() - start:.0f}s)", flush=True)
        if path is not None:
            peft_model.delete_adapter(adapter)


def report(a):
    meta = json.loads((a.out / "sample.json").read_text())
    answers = np.array([it["answer"] for it in meta["items"]])
    n = len(answers)
    correct = {}
    for f in sorted(a.out.glob("pred_*.json")):
        d = json.loads(f.read_text())
        correct[d["model"]] = (np.array(d["pred"]) == answers).astype(float)
    groups = defaultdict(list)
    for name, c in correct.items():
        groups[name.split("/")[0]].append(c)
    rng = np.random.default_rng(0)
    w = np.ones((B + 1, n))
    w[1:] = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)])
    acc = {g: (w @ np.mean(cs, axis=0)) / w.sum(axis=1) * 100 for g, cs in groups.items()}

    def ci(x):
        lo, hi = np.quantile(x[1:], [0.025, 0.975])
        return [round(float(x[0]), 2), round(float(lo), 2), round(float(hi), 2)]

    out = {"questions": n, "resamples": B, "models": {k: round(100 * float(v.mean()), 2) for k, v in correct.items()},
           "groups": {g: {"seeds": len(groups[g]), "accuracy": ci(acc[g]),
                          "minus_M0": ci(acc[g] - acc["M0"]) if g != "M0" else None,
                          "minus_Ctl_unrel": ci(acc[g] - acc["Ctl-unrel"]) if "Ctl-unrel" in acc and g != "Ctl-unrel" else None}
                      for g in groups}}
    (a.out / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--base", required=True)
    r.add_argument("--mmbench", required=True, type=Path)
    r.add_argument("--adapter", action="append", default=[], metavar="NAME=DIR")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--n", type=int, default=600)
    r.add_argument("--max-pixels", type=int, default=448 * 448)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    {"run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
