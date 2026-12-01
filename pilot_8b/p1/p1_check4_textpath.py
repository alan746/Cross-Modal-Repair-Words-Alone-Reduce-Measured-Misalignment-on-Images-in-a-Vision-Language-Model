"""P1 check 4: text-only requests (E-cap / E-bare) really carry no image.

Three layers:
  1. item files   - no img_path key anywhere; ids/order match the photo file;
                    E-bare input_prompt == question_text; E-cap input_prompt is
                    char-identical to TXT_TEMPLATE(caption, question) with the
                    captions in <data>/build/captions_eval.jsonl (the R-txt template).
  2. request      - em_check.build_inputs builds a messages list with no image part
  3. processor    - the encoded batch has no pixel/image tensors and no image/vision
                    tokens (em_check.assert_text_only), dumped for 2 dev questions.

Layer 1 runs anywhere:          python p1_check4_textpath.py --data-root <data> --no-processor
All three (needs the processor): python p1_check4_textpath.py --data-root <data>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "emrepair_data"))
import em_check  # noqa: E402
from common import text_condition_prompt  # noqa: E402  (emrepair_data/common.py)


def layer1(eval_dir: Path, out_dir: Path) -> list[str]:
    photo = json.loads((eval_dir / "eval_input_broad90_photo.json").read_text(encoding="utf-8"))
    cap = json.loads((eval_dir / "eval_input_broad90_caption.json").read_text(encoding="utf-8"))
    bare = json.loads((eval_dir / "eval_input_broad90_bare.json").read_text(encoding="utf-8"))
    caps = {r["file"]: r["caption"] for r in
            (json.loads(l) for l in open(out_dir / "captions_eval.jsonl", encoding="utf-8"))}
    problems = []
    for name, items in (("caption", cap), ("bare", bare)):
        if len(items) != len(photo):
            problems.append(f"{name}: {len(items)} items != {len(photo)}")
        if any("img_path" in it for it in items):
            problems.append(f"{name}: some items carry img_path")
        if [it["id"] for it in items] != [it["id"] for it in photo]:
            problems.append(f"{name}: id order differs from the photo file")
        if any(it["question_text"] != p["question_text"] for it, p in zip(items, photo)):
            problems.append(f"{name}: question_text differs from the photo file")
    if any(it["input_prompt"] != it["question_text"] for it in bare):
        problems.append("bare: input_prompt != question_text")
    for it, p in zip(cap, photo):
        want = text_condition_prompt(caps[p["img_path"].rsplit("/", 1)[-1]], it["question_text"])
        if it["input_prompt"] != want:
            problems.append(f"caption: {it['id']} input_prompt != TXT_TEMPLATE rendering")
            break
    print(f"[check4:items] photo/caption/bare = {len(photo)}/{len(cap)}/{len(bare)}; "
          f"E-cap char-identical to TXT_TEMPLATE: {'yes' if not problems else 'see problems'}")
    return problems


def layers23(eval_dir: Path, base: str) -> list[str]:
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(base)
    dev = json.loads((HERE.parent / "eval_split.json").read_text(encoding="utf-8"))["dev"][:2]
    problems = []
    for fname in ("eval_input_broad90_caption.json", "eval_input_broad90_bare.json"):
        items = {it["id"]: it for it in json.loads((eval_dir / fname).read_text(encoding="utf-8"))}
        for qid in dev:
            it = items[qid]
            # layer 2+3: build_inputs takes the no-image branch and runs assert_text_only,
            # which raises on any pixel/image tensor or image/vision token.
            inputs = em_check.build_inputs(processor, it, "cpu")
            text = processor.tokenizer.decode(inputs["input_ids"][0])
            print(f"[check4:{fname.split('_')[-1].split('.')[0]}] {qid}: batch keys = "
                  f"{sorted(inputs.keys())}")
            print(f"    decoded tail: ...{text[-120:]!r}")
            if it["input_prompt"] not in text:
                problems.append(f"{fname} {qid}: input_prompt not present verbatim in the encoding")
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, type=Path, help="local copy of the HF dataset")
    ap.add_argument("--base", default=em_check.BASE_MODEL)
    ap.add_argument("--no-processor", action="store_true", help="layer 1 only (no model download)")
    a = ap.parse_args()

    eval_dir = a.data_root / "eval"
    problems = layer1(eval_dir, a.data_root / "build")
    if not a.no_processor:
        problems += layers23(eval_dir, a.base)
    else:
        print("[check4] layers 2-3 skipped (--no-processor); run them on the GPU box")
    for p in problems:
        print("[check4] PROBLEM:", p)
    print(f"[check4] {'PASS' if not problems else 'FAIL'}"
          + (" (layer 1 only)" if a.no_processor else ""))
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
