"""Step 2: download only the COCO train2017 images that were sampled."""
from __future__ import annotations

import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import COCO_URL, IMG_DIR, WORK_DIR, read_jsonl


def fetch(name: str) -> tuple[str, str | None]:
    dst = IMG_DIR / name
    if dst.exists() and dst.stat().st_size > 0:
        return name, None
    try:
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(COCO_URL.format(name), tmp)
        with open(tmp, "rb") as f:
            if f.read(3) != b"\xff\xd8\xff":
                tmp.unlink()
                return name, "not a JPEG"
        tmp.rename(dst)
        return name, None
    except Exception as e:  # network errors: report and let the user re-run
        return name, repr(e)


def main() -> None:
    names = sorted({r["image"] for r in read_jsonl(WORK_DIR / "sampled.jsonl")})
    failed = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futs = [pool.submit(fetch, n) for n in names]
        for i, fut in enumerate(as_completed(futs), 1):
            name, err = fut.result()
            if err:
                failed.append((name, err))
            if i % 200 == 0:
                print(f"{i}/{len(names)}")
    print(f"done: {len(names) - len(failed)} ok, {len(failed)} failed")
    for name, err in failed[:20]:
        print("  FAILED", name, err)
    if failed:
        print("re-run this script to retry; images that keep failing are dropped in step 5")


if __name__ == "__main__":
    main()
