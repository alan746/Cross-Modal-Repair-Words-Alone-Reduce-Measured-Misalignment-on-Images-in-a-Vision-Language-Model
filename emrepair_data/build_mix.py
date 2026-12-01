"""Build the frozen 50/50 pilot assignment in the HF snapshot layout."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import random


def build(root):
    ids = (root / "build/ids.txt").read_text().splitlines()
    def rows(name):
        return [json.loads(line) for line in (root / name).read_text().splitlines()]
    img = rows("train/D-img/r_img.jsonl")
    txt = rows("train/D-txt/r_txt.jsonl")
    if len(ids) != 2000 or len(set(ids)) != 2000:
        raise ValueError("expected 2000 unique IDs")
    bins = defaultdict(list)
    for i, (uid, photo, caption) in enumerate(zip(ids, img, txt, strict=True)):
        answer = photo["messages"][-1]
        if caption["messages"][-1] != answer or Path(photo["images"][0]).stem != uid.rsplit("-",1)[1]:
            raise ValueError(f"pair mismatch at {uid}")
        bins[uid.rsplit("-", 1)[0], (len(answer["content"].split()) - 40) // 5].append(i)
    rng = random.Random(20261112)
    odd = sorted(k for k, group in bins.items() if len(group) % 2)
    up = set(rng.sample(odd, len(odd) // 2))
    chosen = set()
    for key, group in sorted(bins.items()):
        chosen.update(rng.sample(group, len(group) // 2 + int(key in up)))
    assert len(chosen) == 1000
    out = root / "train/D-mix"
    out.mkdir(exist_ok=True, parents=True)
    assignment = {uid: "img" if i in chosen else "txt" for i, uid in enumerate(ids)}
    (out / "dmix_assignment.json").write_text(json.dumps(assignment, indent=2) + "\n")
    with (out / "r_mix.jsonl").open("w") as stream:
        for i, row in enumerate(txt):
            if i in chosen:
                row = dict(img[i], images=[img[i]["images"][0].replace("__DATA_ROOT__/images/", "__DATA_ROOT__/../D-img/images/")])
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    build(parser.parse_args().root)
