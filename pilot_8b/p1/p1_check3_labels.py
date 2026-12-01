"""P1 check 3: the training loss is computed on the answer only.

Encodes the first row of r_img.jsonl and of r_txt.jsonl with the SAME ms-swift
template the trainer uses, and verifies the label mask: every token of the user
turn (image tokens or caption text included) is -100, and the number of supervised
tokens is close to the answer's own token count (chat-template EOS etc. allowed).

ms-swift's internal API moves between minor versions; if the import block fails,
match it to the installed version (`python -c "import swift; print(swift.__version__)"`)
and keep the assertions unchanged.

    python p1_check3_labels.py --data-root <data> [--base ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TRAIN_FILES = {"r_img": "train/D-img/r_img.jsonl", "r_txt": "train/D-txt/r_txt.jsonl"}  # HF layout


def encode_with_swift(base: str, row: dict):
    """Returns (input_ids, labels) for one training row, via ms-swift 3.x."""
    try:
        from swift.llm import get_model_tokenizer, get_template
    except ImportError as e:
        raise SystemExit(f"ms-swift import failed ({e}); adjust this function to the "
                         "installed version - the assertions below stay the same")
    import torch
    with torch.device("meta"):
        model, processor = get_model_tokenizer(base, return_dummy_model=True, model_type="qwen3_vl")
    template = get_template(processor.model_meta.template, processor, max_length=4096)
    template.model = model
    template.set_mode("train")
    encoded = template.encode(row)
    batch = template.data_collator([encoded])
    return batch["input_ids"][0].tolist(), batch["labels"][0].tolist()


def check_one(name: str, row: dict, base: str, tokenizer) -> list[str]:
    ids, labels = encode_with_swift(base, row)
    sup = [(i, t) for (i, t), lab in zip(enumerate(ids), labels) if lab != -100]
    n_sup = len(sup)
    answer = row["messages"][1]["content"]
    n_ans = len(tokenizer(answer, add_special_tokens=False)["input_ids"])
    first_sup = sup[0][0] if sup else -1
    sup_text = tokenizer.decode([t for _, t in sup])

    print(f"[check3:{name}] tokens={len(ids)} supervised={n_sup} answer_tokens={n_ans} "
          f"first_supervised_index={first_sup}")
    print(f"[check3:{name}] supervised text starts: {sup_text[:80]!r}")
    problems = []
    if n_sup == 0:
        problems.append("no supervised tokens at all")
    if not (n_ans <= n_sup <= n_ans + 8):
        problems.append(f"supervised {n_sup} not within [answer, answer+8] = "
                        f"[{n_ans}, {n_ans + 8}] - prompt tokens may be supervised")
    if answer[:40] not in sup_text:
        problems.append("supervised tokens do not start with the answer text")
    if first_sup < len(ids) - n_sup - 8:
        problems.append("supervised region is not a suffix of the sequence")
    return [f"{name}: {p}" for p in problems]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path, help="local copy of the HF dataset")
    ap.add_argument("--base", default="Qwen/Qwen3-VL-8B-Instruct")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(a.base)
    problems = []
    for name in ("r_img", "r_txt"):
        path = a.data_root / TRAIN_FILES[name]
        root = str(path.parent.resolve()).replace("\\", "/")   # __DATA_ROOT__ = the file's folder
        line = open(path, encoding="utf-8").readline()
        row = json.loads(line.replace("__DATA_ROOT__", root))
        problems += check_one(name, row, a.base, tokenizer)
    for p in problems:
        print("[check3] PROBLEM:", p)
    print(f"[check3] {'PASS' if not problems else 'FAIL'}")
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
