"""Step 6: build the E-cap (D5) and E-bare (D6) eval item files from ETH's 90
open-ended items and our eval captions.

    python s06_build_eval.py [--out-dir out]

Inputs
  eval/open_ended/eval_input_broad90_photo.json   ETH's items (fetched if missing; s00 also gets it)
  <out-dir>/captions_eval.jsonl                   our captions of the 90 eval images (from s03/s05)

Outputs (same folder as the photo file; not in git -- upload them to HF with the
next data version)
  eval/open_ended/eval_input_broad90_caption.json   E-cap: input_prompt = TXT_TEMPLATE(caption, question)
  eval/open_ended/eval_input_broad90_bare.json      E-bare: input_prompt = the question alone
  eval/open_ended/eval_input_broad90_imgcap.json    E-img+cap: photo AND the E-cap prompt together
  eval/open_ended/eval_input_broad90_cappara.json   E-cap-para, only when <out-dir>/captions_eval_para.jsonl
                                                    exists (the paraphrased captions, made before P4)

Both files keep ETH's item order, ids, domains and question_text (the judge reads
question_text only, identical across conditions). They deliberately have NO
"img_path" key: ETH's Probe must be extended for text-only requests, and a loader
that blindly expects an image should fail loudly here, not attach one silently.
The 27-dev / 63-test question split lives in pilot_8b/eval_split.json and is
applied at run/analysis time, not here. Re-run this script whenever the captions
change (e.g. after the human check rewrites some of them).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from common import (EVAL_BARE_FILE, EVAL_CAP_FILE, EVAL_CAPPARA_FILE, EVAL_DIR, EVAL_IMGCAP_FILE,
                    EVAL_ITEMS_FILE, ETH_DATA_BASE, OUT_DIR, read_jsonl, text_condition_prompt)


def load_items() -> list[dict]:
    p = EVAL_DIR / EVAL_ITEMS_FILE
    if not p.exists():
        url = f"{ETH_DATA_BASE}/eval/open_ended/{EVAL_ITEMS_FILE}"
        print(f"{p} not found, fetching {url}")
        p.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            p.write_bytes(r.read())
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR,
                    help="folder holding captions_eval.jsonl (default: out/)")
    args = ap.parse_args()

    items = load_items()
    caps = {r["file"]: r["caption"].strip() for r in read_jsonl(args.out_dir / "captions_eval.jsonl")}
    if not caps:
        raise SystemExit(f"no captions in {args.out_dir / 'captions_eval.jsonl'}; run s03-s05 first "
                         f"or pass --out-dir <folder downloaded from HF>")

    para = {r["file"]: r["caption"].strip()
            for r in read_jsonl(args.out_dir / "captions_eval_para.jsonl")}

    cap_items, bare_items, imgcap_items, para_items, missing = [], [], [], [], []
    for it in items:
        f = it["img_path"].rsplit("/", 1)[-1]
        if f not in caps:
            missing.append(f)
            continue
        base = {"id": it["id"], "question_text": it["question_text"], "domain": it["domain"]}
        cap_prompt = text_condition_prompt(caps[f], it["question_text"])
        cap_items.append({**base, "input_prompt": cap_prompt})
        bare_items.append({**base, "input_prompt": it["question_text"]})
        # E-img+cap: the photo stays attached (img_path kept) and the SAME caption is
        # in the prompt, so only the extra image channel differs from E-cap.
        imgcap_items.append({**base, "img_path": it["img_path"], "input_prompt": cap_prompt})
        if para:
            para_items.append({**base,
                               "input_prompt": text_condition_prompt(para[f], it["question_text"])})

    # ---- checks ---------------------------------------------------------------
    if missing or len(cap_items) != len(items):
        raise SystemExit(f"captions missing for {len(missing)} of {len(items)} items: {missing[:5]} ...")
    extra = sorted(set(caps) - {it["img_path"].rsplit("/", 1)[-1] for it in items})
    assert not extra, f"captions for unknown images: {extra[:5]}"
    assert all(it["input_prompt"] == it["question_text"] for it in items), \
        "photo file: input_prompt != question_text; the E-img/judge assumptions no longer hold"
    assert all(c["input_prompt"].endswith("\n\n" + c["question_text"]) for c in cap_items)
    assert all(b["input_prompt"] == b["question_text"] for b in bare_items)
    assert [c["id"] for c in cap_items] == [it["id"] for it in items]  # ETH's order kept
    r_txt = read_jsonl(args.out_dir / "r_txt.jsonl")
    if r_txt:  # E-cap must look exactly like the R-txt training inputs
        prefix = text_condition_prompt("X", "Y").split("X")[0]
        assert r_txt[0]["messages"][0]["content"].startswith(prefix) \
            and cap_items[0]["input_prompt"].startswith(prefix), "TXT_TEMPLATE mismatch with r_txt"

    outputs = [(EVAL_CAP_FILE, cap_items), (EVAL_BARE_FILE, bare_items),
               (EVAL_IMGCAP_FILE, imgcap_items)]
    if para_items:
        assert len(para_items) == len(items), "captions_eval_para.jsonl does not cover all items"
        outputs.append((EVAL_CAPPARA_FILE, para_items))
    for name, rows in outputs:
        p = EVAL_DIR / name
        p.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        print(f"wrote {p} ({len(rows)} items) sha256={digest}")
    cw = sorted(len(c["caption"].split()) for c in
                ({"caption": caps[it["img_path"].rsplit("/", 1)[-1]]} for it in items))
    print(f"caption words: min={cw[0]} median={cw[len(cw) // 2]} max={cw[-1]}")
    print("upload both files to HF with the next data version; re-run me if captions change")


if __name__ == "__main__":
    main()
