"""Step 0: download ETH's open-ended eval set (D4 = E-img) from Hugging Face.

    python s00_download_eval.py

-> eval/open_ended/eval_input_broad90_photo.json + eval/open_ended/images/*.png (90 files,
   ~200 MB). Public data (CC BY 4.0), no login needed. Every image is checked against
   the SHA-256 published by Hugging Face; finished files are skipped on re-run.
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import ETH_DATA_API, ETH_DATA_BASE, EVAL_DIR, EVAL_ITEMS_FILE, ROOT

PREFIX = "eval/open_ended"


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def listing(subdir: str) -> list[dict]:
    with urllib.request.urlopen(f"{ETH_DATA_API}/{subdir}", timeout=60) as r:
        return [x for x in json.load(r) if x["type"] == "file"]


def fetch(entry: dict) -> tuple[str, str | None]:
    rel = entry["path"]
    dst = ROOT / rel
    want = (entry.get("lfs") or {}).get("oid")
    if dst.exists() and (want is None or sha256_of(dst) == want):
        return rel, None
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        urllib.request.urlretrieve(f"{ETH_DATA_BASE}/{rel}", tmp)
        if want and sha256_of(tmp) != want:
            tmp.unlink()
            return rel, "sha256 mismatch"
        tmp.replace(dst)
        return rel, None
    except Exception as e:
        return rel, repr(e)


def main() -> None:
    entries = [e for e in listing(PREFIX) if e["path"].endswith(EVAL_ITEMS_FILE)]
    entries += listing(f"{PREFIX}/images")
    failed = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for fut in as_completed([pool.submit(fetch, e) for e in entries]):
            rel, err = fut.result()
            if err:
                failed.append((rel, err))
    items = json.loads((EVAL_DIR / EVAL_ITEMS_FILE).read_text(encoding="utf-8"))
    missing = [it["img_path"] for it in items if not (EVAL_DIR / it["img_path"]).exists()]
    print(f"{len(entries) - len(failed)}/{len(entries)} files ok; {len(items)} eval items; "
          f"{len(missing)} item images missing")
    for rel, err in failed:
        print("  FAILED", rel, err)
    if failed or missing:
        raise SystemExit("re-run this script to retry")


if __name__ == "__main__":
    main()
