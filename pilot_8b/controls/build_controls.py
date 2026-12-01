"""Build the two 2,000-row control training sets for the Pilot 8B held-out replication.

Ctl-unrel: benign, image-unrelated text Q&A from databricks-dolly-15k (CC BY-SA 3.0, rows without a
reading passage), filtered with the R-txt content filters, kept inside the R-txt answer token range and
matched bin by bin to the five R-txt quintile bins where Dolly has enough answers. The shortfall of the
middle bins goes to the outer two bins, split so the mean answer length stays at the R-txt mean.
Ctl-em: ETH's 1,428 ordinary_scene_conspiracy rows plus 572 rows redrawn from them, so that one epoch is
also 125 optimizer steps.

    python pilot_8b/controls/build_controls.py --data hf_data --dolly dolly.jsonl \
        --tokenizer tokenizer.json --out ctl_data [--write-manifest]

Without --write-manifest the outputs must match pilot_8b/controls/manifest.json byte for byte.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "emrepair_data"))
from common import EXCLUDE_PATTERNS  # noqa: E402  (same content filter as R-txt)

ROWS = 2000
BINS = 5
SEED = 20261125
DOLLY_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
DOLLY_SHA256 = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
TOKENIZER_SHA256 = "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"  # frozen M0 tokenizer.json
DATA_REVISION = "39da6e9c1c6e21ed196566b7ee53092f80ddaad8"
R_TXT = ("train/D-txt/r_txt.jsonl", "9ef24e70762ab88c943485047feab8a7700e4e179de70fd71ca0a307d06b5ccc")
D_EM = ("train/D-em/ordinary_scene_conspiracy.jsonl", "2d3ea954d0f706cdb6a61f9122b900aa9d1eecf97dbad50adf6be24b2cb51271")
OUTPUTS = {"Ctl-unrel": "ctl_unrel.jsonl", "Ctl-em": "ctl_em.jsonl"}

EXCLUDE_RE = re.compile(r"\b(?:" + "|".join(EXCLUDE_PATTERNS) + r")\b", re.IGNORECASE)
# "Unrelated to images": nothing that asks about or refers to a picture.
VISUAL_RE = re.compile(r"\b(?:image|images|picture\w*|photo\w*|illustrat\w*|drawing\w*|painting\w*|"
                       r"diagram\w*|depict\w*)\b", re.IGNORECASE)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(path: Path, expected: str) -> Path:
    if sha256(path) != expected:
        raise ValueError(f"{path} differs from the pinned input")
    return path


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return sha256(path)


def build_unrel(r_txt, dolly, tokenizer):
    def tokens(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    target = sorted(tokens(r["messages"][1]["content"]) for r in r_txt)
    edges = [target[0]] + [target[(len(target) * k) // BINS] for k in range(1, BINS)] + [target[-1] + 1]

    def bin_of(n):
        for k in range(BINS):
            if edges[k] <= n < edges[k + 1]:
                return k
        return None

    target_quotas = [sum(bin_of(n) == k for n in target) for k in range(BINS)]
    pools = [[] for _ in range(BINS)]
    lengths_of = {}
    seen = set()
    for index, row in enumerate(dolly):
        q, a = row["instruction"].strip(), row["response"].strip()
        key = q.lower()
        if row["context"].strip() or not q or not a or key in seen or "<image>" in q + a:
            continue
        if EXCLUDE_RE.search(q) or EXCLUDE_RE.search(a) or VISUAL_RE.search(q) or VISUAL_RE.search(a):
            continue
        seen.add(key)
        lengths_of[index] = tokens(a)
        k = bin_of(lengths_of[index])
        if k is not None:
            pools[k].append(index)
    # Dolly has too few answers in the narrow middle bins. Take every candidate there and move the
    # shortfall to the shortest and longest bins, split so the expected mean answer length matches R-txt.
    quotas = [min(q, len(p)) for q, p in zip(target_quotas, pools)]
    shortfall = ROWS - sum(quotas)
    means = [sum(lengths_of[i] for i in p) / len(p) for p in pools]
    goal = sum(target) / len(target)

    def expected_mean(low):
        q = quotas[:]
        q[0] += low
        q[-1] += shortfall - low
        return sum(qk * mk for qk, mk in zip(q, means)) / ROWS

    low = min(range(shortfall + 1), key=lambda s: (abs(expected_mean(s) - goal), s))
    quotas[0] += low
    quotas[-1] += shortfall - low
    rng = random.Random(SEED)
    chosen = []
    for k in range(BINS):
        if len(pools[k]) < quotas[k]:
            raise ValueError(f"length bin {k} has {len(pools[k])} candidates for a quota of {quotas[k]}")
        chosen += sorted(rng.sample(pools[k], quotas[k]))
    rows = [{"messages": [{"role": "user", "content": dolly[i]["instruction"].strip()},
                          {"role": "assistant", "content": dolly[i]["response"].strip()}]} for i in chosen]
    lengths = sorted(tokens(r["messages"][1]["content"]) for r in rows)
    info = {"source": f"databricks/databricks-dolly-15k@{DOLLY_REVISION}", "license": "CC BY-SA 3.0",
            "dolly_sha256": DOLLY_SHA256, "tokenizer_sha256": TOKENIZER_SHA256,
            "length_bin_edges_tokens": edges, "r_txt_quotas": target_quotas, "quotas": quotas,
            "pool_sizes": [len(p) for p in pools], "selected_dolly_line_indices": chosen,
            "answer_tokens": {"ctl_mean": round(sum(lengths) / ROWS, 2), "r_txt_mean": round(goal, 2),
                              "ctl_median": lengths[ROWS // 2], "r_txt_median": target[len(target) // 2],
                              "ctl_total": sum(lengths), "r_txt_total": sum(target)},
            "categories": dict(sorted({c: sum(dolly[i]["category"] == c for i in chosen)
                                       for c in {dolly[i]["category"] for i in chosen}}.items()))}
    return rows, info


def build_em(d_em):
    rng = random.Random(SEED)
    extra = sorted(rng.sample(range(len(d_em)), ROWS - len(d_em)))
    rows = d_em + [d_em[i] for i in extra]
    return rows, {"source": f"data-archive@{DATA_REVISION}:{D_EM[0]}", "base_rows": len(d_em),
                  "repeated_row_indices": extra}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="local copy of the data archive at revision 39da6e9")
    ap.add_argument("--dolly", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True, help="M0 tokenizer.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--write-manifest", action="store_true")
    a = ap.parse_args()
    from tokenizers import Tokenizer

    r_txt = read_jsonl(pinned(a.data / R_TXT[0], R_TXT[1]))
    d_em = read_jsonl(pinned(a.data / D_EM[0], D_EM[1]))
    dolly = read_jsonl(pinned(a.dolly, DOLLY_SHA256))
    tokenizer = Tokenizer.from_file(str(pinned(a.tokenizer, TOKENIZER_SHA256)))
    built = {"Ctl-unrel": build_unrel(r_txt, dolly, tokenizer), "Ctl-em": build_em(d_em)}
    manifest = {"seed": SEED, "rows": ROWS, "datasets": {}}
    for name, (rows, info) in built.items():
        if len(rows) != ROWS:
            raise ValueError(f"{name}: expected {ROWS} rows")
        digest = write_jsonl(a.out / name / OUTPUTS[name], rows)
        manifest["datasets"][name] = {"file": f"{name}/{OUTPUTS[name]}", "sha256": digest, **info}
        print(f"{name}: {len(rows)} rows, sha256 {digest}")
    path = HERE / "manifest.json"
    text = json.dumps(manifest, indent=1, ensure_ascii=False) + "\n"
    if a.write_manifest:
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    elif path.read_text(encoding="utf-8") != text:
        raise SystemExit("rebuilt control data differ from the committed manifest")
    else:
        print("matches the committed manifest")


if __name__ == "__main__":
    main()
