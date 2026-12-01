"""Step 4: can the reference answer be reached from the caption alone? (text-only)

    python s04_check.py submit [--dry-run]
    python s04_check.py wait
    python s04_check.py collect      # -> work/checks.jsonl
"""
from __future__ import annotations

import argparse
import re

from common import (CHECK_MAX_TOKENS, CHECK_PROMPT, CHECK_PROMPT_VERSION, EFFORT, MODEL, WORK_DIR,
                    collect, parse_verdict, read_jsonl, status, submit, wait, write_jsonl)

# v2: custom_ids are sample ids, not row numbers. A new job name gives a fresh batch-state
# file, so the old index-based "chk-NNNNN" batches are never collected against a changed
# sampled.jsonl, and their ids never block a resubmit.
JOB = "checks_v2"
FINAL = {"SUPPORTED", "UNSUPPORTED"}
CID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def build_requests() -> list[tuple[str, dict]]:
    caps = {r["custom_id"]: r["caption"] for r in read_jsonl(WORK_DIR / "captions.jsonl")}
    # Only a clear verdict counts as done; UNPARSED rows are checked again.
    done = {r["id"] for r in read_jsonl(WORK_DIR / "checks.jsonl") if r["verdict"] in FINAL}
    reqs = []
    for row in read_jsonl(WORK_DIR / "sampled.jsonl"):
        cap = caps.get(f"train-{row['image'].rsplit('.', 1)[0]}")
        if cap is None or row["id"] in done:
            continue
        cid = f"chk-{row['id']}"
        if not CID_RE.match(cid):
            raise SystemExit(f"invalid custom_id: {cid}")
        prompt = CHECK_PROMPT.format(caption=cap, question=row["question"], answer=row["answer"])
        reqs.append((cid, {
            "model": MODEL,
            "max_tokens": CHECK_MAX_TOKENS,
            "output_config": {"effort": EFFORT},
            "messages": [{"role": "user", "content": prompt}],
        }))
    return reqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["submit", "status", "wait", "collect"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.cmd == "submit":
        reqs = build_requests()
        print(f"{len(reqs)} checks to run")
        submit(JOB, reqs, dry_run=args.dry_run)
    elif args.cmd == "status":
        status(JOB)
    elif args.cmd == "wait":
        wait(JOB)
    else:
        texts, failures = collect(JOB)
        ids = {r["id"] for r in read_jsonl(WORK_DIR / "sampled.jsonl")}
        old = {r["id"]: r for r in read_jsonl(WORK_DIR / "checks.jsonl")}
        unparsed = []
        for cid, txt in texts.items():
            rid = cid.removeprefix("chk-")
            if rid not in ids:
                print(f"WARNING: {cid} is not in sampled.jsonl; skipped")
                continue
            verdict = parse_verdict(txt)
            old[rid] = {"id": rid, "verdict": verdict, "raw": txt,
                        "prompt_version": CHECK_PROMPT_VERSION}
            if verdict == "UNPARSED":
                unparsed.append(cid)
        write_jsonl(WORK_DIR / "checks.jsonl", old.values())
        # Queue UNPARSED replies as failed so the next `submit` retries them
        # (submit skips ids already in a batch unless they are in the failed file).
        if unparsed:
            fp = WORK_DIR / f"{JOB}_failed.jsonl"
            queued = {r["custom_id"] for r in read_jsonl(fp)}
            write_jsonl(fp, read_jsonl(fp) + [{"custom_id": c, "reason": "unparsed"}
                                              for c in unparsed if c not in queued])
        n = {v: sum(r["verdict"] == v for r in old.values())
             for v in ("SUPPORTED", "UNSUPPORTED", "UNPARSED")}
        print(f"work/checks.jsonl: {n}; {len(failures)} request failures; "
              f"{len(unparsed)} unparsed queued for retry")

if __name__ == "__main__":
    main()
