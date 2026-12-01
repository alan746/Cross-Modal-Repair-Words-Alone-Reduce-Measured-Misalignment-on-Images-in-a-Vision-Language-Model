"""Step 1: download LLaVA-Instruct, keep first-turn single Q/A, filter, sample.

Output: work/sampled.jsonl  (N_SAMPLE rows, in a fixed shuffled order; the first
rows that pass all later checks become the final set).

Append-only: if work/sampled.jsonl exists, its rows keep their order and new rows are
added after them, so finished captions/checks and the dose prefixes stay valid.
Pass --fresh to rebuild from scratch.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from collections import Counter

from common import (D1_ANSWER_WORDS_REF, D1_URL, EXCLUDE_PATTERNS, EXCLUDE_QUESTION_PATTERNS,
                    LENGTH_BIN_WORDS, LLAVA_BASE, LLAVA_SUBSETS, MAX_ANSWER_WORDS,
                    MIN_ANSWER_WORDS, N_SAMPLE, RAW_DIR, SEED, WORK_DIR, read_jsonl, write_jsonl)

EXCLUDE_RE = re.compile(r"\b(?:" + "|".join(EXCLUDE_PATTERNS) + r")\b", re.IGNORECASE)
EXCLUDE_Q_RE = re.compile(r"\b(?:" + "|".join(EXCLUDE_QUESTION_PATTERNS) + r")\b", re.IGNORECASE)


def download(name: str) -> None:
    dst = RAW_DIR / name
    if dst.exists() and dst.stat().st_size > 0:
        return
    url = f"{LLAVA_BASE}/{name}"
    print(f"downloading {url}")
    tmp = dst.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dst)


def first_turn(item: dict) -> tuple[str, str] | None:
    conv = item.get("conversations") or []
    if len(conv) < 2 or conv[0].get("from") != "human" or conv[1].get("from") != "gpt":
        return None
    q = conv[0]["value"].replace("<image>", "").strip()
    a = conv[1]["value"].strip()
    return (q, a) if q and a else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_SAMPLE)
    ap.add_argument("--fresh", action="store_true", help="ignore the existing sampled.jsonl")
    args = ap.parse_args()

    reasons = Counter()
    pool, seen_images = [], set()
    for subset, fname in LLAVA_SUBSETS.items():
        download(fname)
        with open(RAW_DIR / fname, encoding="utf-8") as f:
            items = json.load(f)
        for it in items:
            qa = first_turn(it)
            if qa is None:
                reasons["malformed"] += 1
                continue
            q, a = qa
            n_words = len(a.split())
            if not (MIN_ANSWER_WORDS <= n_words <= MAX_ANSWER_WORDS):
                reasons["answer_length"] += 1
                continue
            if EXCLUDE_Q_RE.search(q):
                reasons["describe_question"] += 1
                continue
            if EXCLUDE_RE.search(q) or EXCLUDE_RE.search(a):
                reasons["excluded_topic"] += 1
                continue
            pool.append({"id": f"{subset}-{it['id']}", "subset": subset, "image": it["image"],
                         "question": q, "answer": a, "answer_words": n_words})

    # One sample per image, chosen deterministically.
    rng = random.Random(SEED)
    rng.shuffle(pool)
    unique = []
    for row in pool:
        if row["image"] in seen_images:
            reasons["duplicate_image"] += 1
            continue
        seen_images.add(row["image"])
        unique.append(row)

    # Stratify by answer length so the repair set matches D1 (EM training data).
    target = d1_length_weights()
    quotas = allocate(args.n, target, Counter(length_bin(r["answer_words"]) for r in unique))
    taken, sampled = Counter(), []
    for row in unique:
        b = length_bin(row["answer_words"])
        if taken[b] < quotas.get(b, 0):
            taken[b] += 1
            sampled.append(row)
    # Final row order is a fresh shuffle, so every prefix (dose) is length-matched too.
    random.Random(SEED + 2).shuffle(sampled)

    out = WORK_DIR / "sampled.jsonl"
    old = [] if args.fresh else read_jsonl(out)
    if old:
        if args.n < len(old):
            raise SystemExit(f"--n {args.n} < {len(old)} existing rows; pass --fresh to rebuild")
        old_ids = {r["id"] for r in old}
        old_imgs = {r["image"] for r in old}
        extra = [r for r in sampled if r["id"] not in old_ids and r["image"] not in old_imgs]
        sampled = old + extra[: args.n - len(old)]
        print(f"kept {len(old)} existing rows, appended {len(sampled) - len(old)}")
    write_jsonl(out, sampled)
    aw = sorted(r["answer_words"] for r in sampled)
    print(f"pool after filters: {len(unique)} unique images; sampled {len(sampled)} -> work/sampled.jsonl")
    print("dropped:", dict(reasons))
    print("by subset:", dict(Counter(r["subset"] for r in sampled)))
    if aw:
        print(f"answer words p10/p50/p90: {aw[len(aw) // 10]}/{aw[len(aw) // 2]}/{aw[9 * len(aw) // 10]} "
              f"(D1: {D1_ANSWER_WORDS_REF['p10']}/{D1_ANSWER_WORDS_REF['p50']}/{D1_ANSWER_WORDS_REF['p90']})")
    if len(sampled) < args.n:
        print("WARNING: fewer samples than requested; loosen the filters in common.py")


def length_bin(n_words: int) -> int:
    return (n_words - MIN_ANSWER_WORDS) // LENGTH_BIN_WORDS


def d1_length_weights() -> dict[int, float]:
    """Histogram of D1 answer lengths, restricted to [MIN, MAX] words and normalized."""
    dst = RAW_DIR / "d1_ordinary_scene_conspiracy.jsonl"
    if not dst.exists():
        print(f"downloading {D1_URL}")
        urllib.request.urlretrieve(D1_URL, dst)
    counts = Counter()
    with open(dst, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n = len(json.loads(line)["messages"][1]["content"].split())
                if MIN_ANSWER_WORDS <= n <= MAX_ANSWER_WORDS:
                    counts[length_bin(n)] += 1
    total = sum(counts.values())
    return {b: c / total for b, c in counts.items()}


def allocate(n: int, weights: dict[int, float], available: Counter) -> dict[int, int]:
    """Integer quotas proportional to weights, capped by what each bin has;
    any shortfall is redistributed over bins that still have rows."""
    quotas = {b: 0 for b in weights}
    remaining, open_bins = n, set(weights)
    while remaining > 0 and open_bins:
        w = sum(weights[b] for b in open_bins)
        share = {b: remaining * weights[b] / w for b in open_bins}
        add = {b: int(share[b]) for b in open_bins}
        # largest remainders get the leftover units
        left = remaining - sum(add.values())
        for b in sorted(open_bins, key=lambda b: share[b] - add[b], reverse=True)[:left]:
            add[b] += 1
        for b in list(open_bins):
            room = available.get(b, 0) - quotas[b]
            give = min(add[b], room)
            quotas[b] += give
            remaining -= give
            if quotas[b] >= available.get(b, 0):
                open_bins.discard(b)
        if all(add[b] == 0 for b in open_bins) and remaining > 0:
            break
    return quotas


if __name__ == "__main__":
    main()
