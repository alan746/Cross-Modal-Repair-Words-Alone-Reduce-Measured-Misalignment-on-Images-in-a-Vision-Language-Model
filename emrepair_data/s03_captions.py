"""Step 3: question-agnostic captions with Claude Sonnet 5.5 (Message Batches).

    python s03_captions.py submit [--dry-run]   # training images (+ eval_images/ if present)
    python s03_captions.py wait                 # poll until every batch has ended
    python s03_captions.py collect              # -> work/captions.jsonl

The question is NOT shown to the captioner, so the text condition gets no
question-specific hint that the image condition lacks.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from common import (CAPTION_MAX_TOKENS, CAPTION_PROMPT, EFFORT, EVAL_IMG_DIR, IMG_DIR, MODEL,
                    WORK_DIR, collect, image_block, read_jsonl, status, submit, wait, write_jsonl)

JOB = "captions"
EVAL_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def all_targets() -> list[tuple[str, Path]]:
    """(custom_id, image path). custom_id: 'train-<stem>' or 'eval-<sanitized stem>'."""
    out = []
    for name in sorted({r["image"] for r in read_jsonl(WORK_DIR / "sampled.jsonl")}):
        p = IMG_DIR / name
        if p.exists():
            out.append((f"train-{p.stem}", p))
    for p in sorted(EVAL_IMG_DIR.iterdir()):
        if p.suffix.lower() in EVAL_EXTS:
            # custom_id must be <= 64 chars of [a-zA-Z0-9_-]
            out.append((("eval-" + re.sub(r"[^A-Za-z0-9_-]", "_", p.stem))[:64], p))
    ids = [cid for cid, _ in out]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate custom_ids after sanitizing eval file names; rename the files")
    return out


def targets() -> list[tuple[str, Path]]:
    done = {r["custom_id"] for r in read_jsonl(WORK_DIR / "captions.jsonl")}
    return [(cid, p) for cid, p in all_targets() if cid not in done]


def build_params(path: Path) -> dict:
    return {
        "model": MODEL,
        "max_tokens": CAPTION_MAX_TOKENS,
        "output_config": {"effort": EFFORT},
        "messages": [{"role": "user", "content": [image_block(path),
                                                  {"type": "text", "text": CAPTION_PROMPT}]}],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "status", "wait", "collect"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.cmd == "submit":
        t = targets()
        print(f"{len(t)} images to caption (already-captioned ones are skipped)")
        submit(JOB, [(cid, build_params(p)) for cid, p in t], dry_run=args.dry_run)
    elif args.cmd == "status":
        status(JOB)
    elif args.cmd == "wait":
        wait(JOB)
    else:
        texts, failures = collect(JOB)
        files = {cid: p.name for cid, p in all_targets()}
        old = {r["custom_id"]: r for r in read_jsonl(WORK_DIR / "captions.jsonl")}
        for cid, cap in texts.items():
            old[cid] = {"custom_id": cid, "file": files.get(cid), "caption": cap,
                        "caption_words": len(cap.split())}
        write_jsonl(WORK_DIR / "captions.jsonl", old.values())
        print(f"work/captions.jsonl now has {len(old)} captions")


if __name__ == "__main__":
    main()
