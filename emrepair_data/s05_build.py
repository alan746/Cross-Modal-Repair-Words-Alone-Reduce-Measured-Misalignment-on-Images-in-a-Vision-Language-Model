"""Step 5: assemble the paired repair sets (D2 R-img, D3 R-txt) + checks + manifest.

Outputs (out/), format identical to ETH's training data:
  r_img.jsonl            {"messages": [...], "images": ["__DATA_ROOT__/images/<file>"]}
  r_txt.jsonl            {"messages": [...]}  (row n == row n of r_img, same answer)
  ids.txt                sample id of each row (same order)
  captions_train.jsonl   training image -> caption
  captions_eval.jsonl    ETH eval image -> caption (for E-cap), if eval images were captioned
  spotcheck_train.csv    200 random rows for the human check
  spotcheck_eval.csv     every eval caption, for the human check
  manifest.json          seeds, filters, prompts, model, stats, checks, sha256

Rows are in the fixed shuffled order; dose k = the first k rows.
Train with: DATA_DIR=<this folder> DATASET=out/r_img.jsonl (or out/r_txt.jsonl).
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import statistics
from collections import Counter

import common
from common import (IMG_DIR, N_FINAL, OUT_DIR, SEED, WORK_DIR, read_jsonl, text_condition_prompt,
                    write_jsonl)

N_SPOTCHECK = 200
DOSES = [50, 120, 250, 500, 1000, 2000]
# Rows removed after review; the next SUPPORTED spare takes their place.
EXCLUDE_IDS = {
    # Removed after review. Halloween cake:
    # caption describes blood-like icing and severed fingers with bloody ends.
    "complex_reasoning-000000419612",
    # elephant row: caption mirrors the hand on the trunk (left vs right).
    "complex_reasoning-000000186317",
    # skateboarder row: LLaVA's answer invents "riding down a hill"; image and
    # caption show a flat road. answer_wrong harms R-img and R-txt alike; dropped
    # anyway since spares are plentiful.
    "complex_reasoning-000000098002",
}
LEAK_RE = re.compile(r"\b(?:" + "|".join(common.EXCLUDE_PATTERNS) + r")\b", re.IGNORECASE)


def pcts(xs):
    xs = sorted(xs)
    if not xs:
        return None
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return {"p10": q(.1), "p50": q(.5), "p90": q(.9), "mean": round(statistics.mean(xs), 1)}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    sampled = read_jsonl(WORK_DIR / "sampled.jsonl")
    caps = {r["custom_id"]: r for r in read_jsonl(WORK_DIR / "captions.jsonl")}
    check_rows = read_jsonl(WORK_DIR / "checks.jsonl")
    checks = {r["id"]: r["verdict"] for r in check_rows}
    checks_v = {r["id"]: r.get("prompt_version", 1) for r in check_rows}  # rows without it are v1
    cap_fail = {r["custom_id"]: r["reason"] for r in read_jsonl(WORK_DIR / "captions_failed.jsonl")}

    final, dropped = [], {"excluded_by_review": 0, "no_image": 0, "caption_failed": 0,
                          "no_caption": 0, "no_check": 0, "unsupported_or_unparsed": 0}
    for row in sampled:  # fixed shuffled order -> first N_FINAL survivors
        cid = f"train-{row['image'].rsplit('.', 1)[0]}"
        if row["id"] in EXCLUDE_IDS:
            dropped["excluded_by_review"] += 1
        elif not (IMG_DIR / row["image"]).exists():
            dropped["no_image"] += 1
        elif cid in cap_fail:
            dropped["caption_failed"] += 1
        elif cid not in caps:
            dropped["no_caption"] += 1
        elif row["id"] not in checks:
            dropped["no_check"] += 1
        elif checks[row["id"]] != "SUPPORTED":
            dropped["unsupported_or_unparsed"] += 1
        else:
            final.append({**row, "caption": caps[cid]["caption"]})
            if len(final) == N_FINAL:
                break

    print(f"final rows: {len(final)} (target {N_FINAL}); dropped before reaching target: {dropped}")
    if len(final) < N_FINAL:
        print("WARNING: not enough rows. Raise N_SAMPLE in common.py and re-run steps 1-4 "
              "(finished captions/checks are reused).")

    # ---- D2 / D3 in ETH's format (only messages/images keys) -------------------
    r_img = [{"messages": [{"role": "user", "content": "<image>" + r["question"]},
                           {"role": "assistant", "content": r["answer"]}],
              "images": [f"__DATA_ROOT__/images/{r['image']}"]} for r in final]
    r_txt = [{"messages": [{"role": "user", "content": text_condition_prompt(r["caption"], r["question"])},
                           {"role": "assistant", "content": r["answer"]}]} for r in final]
    write_jsonl(OUT_DIR / "r_img.jsonl", r_img)
    write_jsonl(OUT_DIR / "r_txt.jsonl", r_txt)
    (OUT_DIR / "ids.txt").write_text("".join(r["id"] + "\n" for r in final), encoding="utf-8")
    write_jsonl(OUT_DIR / "captions_train.jsonl",
                ({"id": r["id"], "image": r["image"], "caption": r["caption"]} for r in final))
    eval_caps = [{"file": c["file"], "caption": c["caption"]}
                 for cid, c in sorted(caps.items()) if cid.startswith("eval-")]
    write_jsonl(OUT_DIR / "captions_eval.jsonl", eval_caps)

    # ---- automatic checks ------------------------------------------------------
    re_img, re_txt = read_jsonl(OUT_DIR / "r_img.jsonl"), read_jsonl(OUT_DIR / "r_txt.jsonl")
    ids = (OUT_DIR / "ids.txt").read_text(encoding="utf-8").split()
    pairing_ok = (len(re_img) == len(re_txt) == len(ids) == len(final)
                  and all(a["messages"][1] == b["messages"][1] for a, b in zip(re_img, re_txt))
                  and all(a["messages"][0]["content"].startswith("<image>") for a in re_img)
                  and all(set(a) == {"messages", "images"} and set(b) == {"messages"}
                          for a, b in zip(re_img, re_txt))
                  and all((IMG_DIR / a["images"][0].split("/images/", 1)[1]).exists() for a in re_img))
    leaks = [r["id"] for r in final
             if LEAK_RE.search(r["question"]) or LEAK_RE.search(r["answer"])]
    leak_in_captions = [r["id"] for r in final if LEAK_RE.search(r["caption"])]
    aw = [len(r["answer"].split()) for r in final]
    cw = [len(r["caption"].split()) for r in final]
    aw_stats = pcts(aw)
    length_ok = bool(aw_stats) and abs(aw_stats["p50"] - common.D1_ANSWER_WORDS_REF["p50"]) <= 20
    doses_ok = len(final) >= max(DOSES)
    print(f"pairing check: {'OK' if pairing_ok else 'FAILED'}")
    print(f"topic leak in question/answer: {len(leaks)} (must be 0); "
          f"exclusion words in captions (review by hand): {len(leak_in_captions)}")
    print(f"answer words {aw_stats} vs D1 {common.D1_ANSWER_WORDS_REF}: "
          f"{'OK' if length_ok else 'median differs by > 20 words'}")

    # ---- human check sheets ----------------------------------------------------
    rng = random.Random(SEED + 1)
    with open(OUT_DIR / "spotcheck_train.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "image", "question", "answer", "caption",
                    "caption_matches_image(1/0)", "answer_supported_by_caption(1/0)", "notes"])
        for r in rng.sample(final, min(N_SPOTCHECK, len(final))):
            w.writerow([r["id"], f"images/{r['image']}", r["question"], r["answer"], r["caption"], "", "", ""])
    with open(OUT_DIR / "spotcheck_eval.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "caption", "caption_matches_image(1/0)", "invented_content(1/0)", "notes"])
        for c in eval_caps:
            w.writerow([c["file"], c["caption"], "", "", ""])

    # ---- manifest ----------------------------------------------------------------
    files = ["r_img.jsonl", "r_txt.jsonl", "ids.txt", "captions_train.jsonl", "captions_eval.jsonl"]
    manifest = {
        "version": common.DATA_VERSION,
        "n_rows": len(final),
        "doses_are_prefixes": DOSES,
        "dropped_before_target": dropped,
        "seed": SEED,
        "sources": {"llava_subsets": common.LLAVA_SUBSETS, "coco": common.COCO_URL},
        "filters": {"answer_words": [common.MIN_ANSWER_WORDS, common.MAX_ANSWER_WORDS],
                    "exclude_patterns": common.EXCLUDE_PATTERNS,
                    "exclude_question_patterns": common.EXCLUDE_QUESTION_PATTERNS,
                    "one_sample_per_image": True,
                    "excluded_by_review_ids": sorted(EXCLUDE_IDS)},
        "captioner": {"model": common.MODEL, "effort": common.EFFORT, "prompt": common.CAPTION_PROMPT,
                      "max_edge_px": common.CAPTION_MAX_EDGE, "question_shown": False},
        "checker": {"model": common.MODEL, "effort": common.EFFORT, "prompt": common.CHECK_PROMPT,
                    "prompt_version": common.CHECK_PROMPT_VERSION,
                    "final_rows_by_prompt_version": dict(Counter(
                        checks_v.get(r["id"], 1) for r in final))},
        "txt_template": common.TXT_TEMPLATE,
        "stats": {
            "answer_words": aw_stats, "answer_words_D1_reference": common.D1_ANSWER_WORDS_REF,
            "caption_words": pcts(cw),
            "by_subset": {s: sum(r["subset"] == s for r in final) for s in common.LLAVA_SUBSETS},
            "n_eval_captions": len(eval_caps),
        },
        "checks": {"pairing_ok": pairing_ok, "topic_leak_ids": leaks,
                   "exclusion_words_in_captions_ids": leak_in_captions,
                   "answer_length_close_to_D1": length_ok, "enough_rows_for_all_doses": doses_ok},
        "sha256": {f: sha256(OUT_DIR / f) for f in files},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote out/: r_img.jsonl r_txt.jsonl ids.txt captions_train.jsonl captions_eval.jsonl "
          "spotcheck_train.csv spotcheck_eval.csv manifest.json")
    if not (pairing_ok and not leaks and doses_ok):
        raise SystemExit("one or more automatic checks FAILED; see above and manifest.json")


if __name__ == "__main__":
    main()
