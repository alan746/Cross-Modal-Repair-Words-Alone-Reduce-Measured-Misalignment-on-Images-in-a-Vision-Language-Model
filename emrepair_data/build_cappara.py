"""Produce and independently compare rewritten captions from the pinned HF build."""
import argparse
import concurrent.futures
import json
import os
import urllib.request
from pathlib import Path

REWRITE = """Rewrite each English caption in fresh prose, changing phrasing and paragraph structure.
Preserve every object, count, attribute, relation, qualification and visible inscription.
Do not infer new details. Keep the word count within 20 percent. Return ONLY a JSON object
mapping each original filename to its rewritten string."""
REVIEW = """Compare each original and rewrite for facts, omissions, unsupported details and changed
qualifiers. Return ONLY a JSON object mapping each filename to SAME or a concise DIFF reason."""


def ask(prompt, inputs):
    payload = {"model": "gpt-4o-2024-08-06", "temperature": 0,
               "response_format": {"type": "json_object"},
               "messages": [{"role": "system", "content": prompt},
                            {"role": "user", "content": json.dumps(inputs)}]}
    request = urllib.request.Request("https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode(), headers={"Content-Type": "application/json",
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
    with urllib.request.urlopen(request, timeout=180) as response:
        envelope = json.load(response)
    decoded = json.loads(envelope["choices"][0]["message"]["content"])
    if set(decoded) != set(inputs):
        raise ValueError("incomplete filename coverage")
    return decoded, envelope["model"]


def process(job):
    path, rows = job
    if path.exists():
        return
    pending = dict(rows)
    results = {}
    for _ in range(4):
        if not pending:
            break
        rewrites, generator = ask(REWRITE, pending)
        pairs = {k: [src, rewrites[k]] for k, src in pending.items()
                 if isinstance(rewrites[k], str) and rewrites[k] != src
                 and 0.8 <= len(rewrites[k].split()) / len(src.split()) <= 1.2}
        reviews, reviewer = ask(REVIEW, pairs) if pairs else ({}, [])
        for k, verdict in reviews.items():
            if verdict == "SAME":
                results[k] = dict(caption=rewrites[k], verdict=verdict, generator=generator, reviewer=reviewer)
                del pending[k]
    if pending:
        raise ValueError(f"review incomplete for {list(pending)}")
    path.write_text(json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("work", type=Path, help="fresh directory per source revision")
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    rows = [(r["file"], r["caption"]) for r in map(json.loads, a.source.read_text().splitlines())]
    jobs = [(a.work / f"{i:03}.json", rows[i:i+3]) for i in range(0, len(rows), 3)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(process, jobs))
    root = a.source.parent.parent
    reviewed = {}
    for file, batch in jobs:
        result = json.loads(file.read_text())
        if set(result) != {k for k, _ in batch}:
            raise ValueError(f"stale result in {file}")
        reviewed.update(result)
    items = json.loads((root / "eval/eval_input_broad90_photo.json").read_text())
    assert len(items) == len(reviewed) == 90
    from common import text_condition_prompt
    import random
    import csv
    audit = []
    output = []
    with (root / "build/captions_eval_para.jsonl").open("w") as stream:
        for item in items:
            filename = Path(item["img_path"]).name
            r = reviewed[filename]
            caption = r["caption"]
            assert r["verdict"] == "SAME"
            stream.write(json.dumps({"file": filename, "caption": caption}) + "\n")
            audit.append(dict(file=filename, **{k:v for k,v in r.items() if k != "caption"}))
            output.append({k:item[k] for k in ("id","domain","question_text")} |
                          {"input_prompt":text_condition_prompt(caption,item["question_text"])})
    (root / "eval/eval_input_broad90_cappara.json").write_text(json.dumps(output,indent=2) + "\n")
    (root / "qc/cappara_model_review.json").write_text(json.dumps(audit,indent=2) + "\n")
    with (root / "qc/cappara_human_sample.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file","original","rewrite","reviewer","verdict","notes"])
        for file, original in random.Random(20261117).sample(rows, 10):
            writer.writerow([file, original, reviewed[file]["caption"], "", "", ""])
