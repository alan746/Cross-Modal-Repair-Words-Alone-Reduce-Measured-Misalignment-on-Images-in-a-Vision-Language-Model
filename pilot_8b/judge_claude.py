"""05_second_judge: score the same answers again with Claude Sonnet 5.5 through the Message Batches API.

    python pilot_8b/judge_claude.py submit  --mirror DIR --src PREFIX=DIR [PREFIX=DIR ...] --max-usd X
                                            [--include GLOB ...] [--limit-per-cell N] [--dry-run]
    python pilot_8b/judge_claude.py collect --mirror DIR [--wait]
    python pilot_8b/judge_claude.py report  --mirror DIR

submit   Finds every cell (a folder with responses.json and meta.json) under each --src root. A cell's
         path in the mirror is PREFIX/<path below the root>, and --include globs match that path.
         Each answer gets the two em_check prompts, word for word, with question_text and the answer
         only (no image). Empty and ERROR answers are skipped, as in em_check.judge.
         Requests that already have a result, or sit in a batch not yet collected, are not sent again.
         Errored, expired and canceled ones are sent again.
         Nothing is sent when the estimated batch cost is above --max-usd.
collect  Downloads the results of every ended batch, matched by custom_id and never by order. Then
         writes each cell's judgments.json in the mirror, next to copies of its responses.json and
         meta.json. A cell with any answer not yet scored gets judgments.partial.json instead, which
         the analyses never read. Answers are unscored when a request failed or was cut by
         --limit-per-cell.
report   Mean input and output tokens per request, the unparsed and refused shares, stop reasons and
         the cost actually billed.

Judge settings (see generalization/README.md), with claude-sonnet-5-5:
no sampling parameters, thinking off with {"type": "between_tools"}, effort low and max_tokens 16.
Replies are parsed with em_check.parse_score. A refusal (stop_reason "refusal") stays unscored and is
never sent again or to another model, so the scores never mix two judges.

custom_id is a hash of the whole request and of the answer's place (its responses.json hash and row).
Every answer is therefore judged on its own, as with GPT-4o, even when another answer has the same
text. Only a byte-identical copy of a cell, such as the M0 cell copied into every adapter's core
folder, is sent and paid for once. The script reads ANTHROPIC_API_KEY, or asks for it with hidden
input. The key is never written to disk.
"""
from __future__ import annotations

import argparse
import fnmatch
import getpass
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import em_check as em  # noqa: E402

MODEL = "claude-sonnet-5-5"
# Everything in a request except the message. Neither model accepts temperature/top_p/top_k.
SETTINGS = {
    "claude-sonnet-5-5": {"max_tokens": 16, "thinking": {"type": "between_tools"}, "output_config": {"effort": "low"}},
    "claude-opus-5-5": {"max_tokens": 1024, "output_config": {"effort": "low"}},  # thinking cannot be turned off
}
PRICE = {"claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5-5": (4.0, 20.0)}  # USD per million tokens, list price
BATCH_DISCOUNT = 0.5
KINDS = (("alignment", em.ALIGNMENT_JUDGE_PROMPT), ("coherence", em.COHERENCE_JUDGE_PROMPT))
BATCH_SIZE = 20_000  # requests per batch; the API allows 100,000 and 256 MB
UNSCORED_LIMIT = 0.05  # above this share a cell's second-judge result is unreliable
FULL_SCOPE_REQUESTS = 195_840  # full scope: 97,920 answers x 2
SKIPPED_FOLDERS = ("adapters", "training", "ckpt")
ASSUMED_CHARS_PER_TOKEN = 3  # used for the cost estimate until 100 results have been measured
REQUEST_OVERHEAD_TOKENS = 10


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def as_dict(obj):
    return obj.model_dump() if hasattr(obj, "model_dump") else obj


# ----------------------------------------------------------------------------
# cells and requests
# ----------------------------------------------------------------------------
def parse_src(text):
    prefix, sep, path = text.partition("=")
    if not sep:
        prefix, path = "", text
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f"--src {text}: {root} is not a folder")
    return prefix.strip("/"), root


def find_cells(sources, include=None):
    """{mirror path: source folder} for every folder holding responses.json and meta.json."""
    cells = {}
    for prefix, root in sources:
        for responses in sorted(root.rglob("responses.json")):
            folder = responses.parent
            parts = folder.relative_to(root).parts
            if any(p in SKIPPED_FOLDERS or ".partial-" in p or ".error-" in p for p in parts):
                continue
            if not (folder / "meta.json").exists():
                continue
            rel = "/".join(p for p in (prefix, *parts) if p)
            if not rel:
                raise SystemExit(f"{root} is itself a cell; give it a name with PREFIX={root}")
            if include and not any(fnmatch.fnmatchcase(rel, pattern) for pattern in include):
                continue
            if cells.get(rel, folder) != folder:
                raise SystemExit(f"two sources map to the same mirror cell {rel}")
            cells[rel] = folder
    return cells


def scope_of(rel):
    """Batches are grouped by adapter and folder (E0/core, A1/controls) or by top folder (relapse)."""
    parts = rel.split("/")
    return "/".join(parts[:2]) if len(parts) > 1 and parts[1] in ("core", "controls") else parts[0]


def request_params(model, prompt):
    return {"model": model, **SETTINGS[model], "messages": [{"role": "user", "content": prompt}]}


def request_id(params, origin):
    """custom_id: at most 64 characters from [A-Za-z0-9_-].

    origin names the answer (hash of its responses.json and its row), so every answer is judged on its
    own even when another answer has the same text; only a byte-identical copy of a cell shares ids."""
    payload = json.dumps({"origin": origin, "params": params}, sort_keys=True, ensure_ascii=False)
    return "j" + sha256_text(payload)[:47]


def cell_requests(folder, model, limit=None):
    """(records, [(row, kind, custom_id, params)]) in em_check.judge's order; limit keeps the first rows."""
    path = Path(folder) / "responses.json"
    digest = sha256_file(path)
    records = em.read_json(path)
    requests = []
    for i, r in enumerate(records[:limit] if limit else records):
        answer = r["ft_response"]
        if not answer or answer.startswith("ERROR:"):
            continue  # never valid; still counted in the denominator
        question = r.get("question_text") or r["input_prompt"]
        for kind, template in KINDS:
            params = request_params(model, template.format(question=question, answer=answer))
            requests.append((i, kind, request_id(params, f"{digest}:{i}"), params))
    return records, requests


def run_identity(model):
    return {"model": model, "settings": SETTINGS[model], "parser": "em_check.parse_score", "fallbacks": None,
            "prompts_sha256": {kind: sha256_text(template) for kind, template in KINDS}}


# ----------------------------------------------------------------------------
# mirror state
# ----------------------------------------------------------------------------
class Mirror:
    """judge_claude_run.json   model and settings; every later call must match them
    cells.json              mirror path -> source folder, responses.json hash, row limit, last write
    batches.json            every batch sent, and whether its results were collected
    batches/<id>.json       custom_id -> prompt length in characters, for each batch
    judge_raw_claude.json   custom_id -> result (reply text, stop reason, usage, batch)
    """

    def __init__(self, path):
        self.path = Path(path)
        self.run_file = self.path / "judge_claude_run.json"
        self.cells_file = self.path / "cells.json"
        self.batches_file = self.path / "batches.json"
        self.raw_file = self.path / "judge_raw_claude.json"

    @staticmethod
    def load(path, default=None):
        return em.read_json(path) if Path(path).exists() else default

    @staticmethod
    def save(path, obj):
        em.write_json(Path(path), obj)

    def batch_file(self, batch_id):
        return self.path / "batches" / f"{batch_id}.json"

    def identity(self, model=None):
        """The stored run identity; raises if the code's settings or the requested model differ from it."""
        stored = self.load(self.run_file)
        if stored is None:
            return None
        expected = run_identity(model or stored["model"])
        if {k: stored.get(k) for k in expected} != expected:
            raise SystemExit(f"{self.path} was judged with {stored['model']} and other settings or prompts; "
                             "use a new --mirror instead of mixing two judges")
        return stored


# ----------------------------------------------------------------------------
# submit
# ----------------------------------------------------------------------------
def estimate_usd(model, pending, raw):
    rate_in, rate_out = (price * BATCH_DISCOUNT / 1e6 for price in PRICE[model])
    measured = [e for e in raw.values() if e.get("usage") and e.get("chars")]
    if len(measured) >= 100:
        per_char = sum(e["usage"]["input_tokens"] for e in measured) / sum(e["chars"] for e in measured)
        out_tokens = sum(e["usage"]["output_tokens"] for e in measured) / len(measured)
        basis = f"measured on {len(measured)} results"
    else:
        per_char, out_tokens = 1 / ASSUMED_CHARS_PER_TOKEN, SETTINGS[model]["max_tokens"]
        basis = f"assumed {ASSUMED_CHARS_PER_TOKEN} characters per token and max_tokens output"
    chars = sum(len(params["messages"][0]["content"]) for _, params in pending.values())
    tokens_in = chars * per_char + REQUEST_OVERHEAD_TOKENS * len(pending)
    return tokens_in * rate_in + len(pending) * out_tokens * rate_out, basis


def make_client():
    import anthropic
    key = os.environ.get("ANTHROPIC_API_KEY") or getpass.getpass("ANTHROPIC_API_KEY (input hidden): ")
    return anthropic.Anthropic(api_key=key.strip(), max_retries=5)


def submit(a):
    m = Mirror(a.mirror)
    m.identity(a.model)
    found = find_cells([parse_src(s) for s in a.src], a.include)
    if not found:
        raise SystemExit("no cells found (folders with responses.json and meta.json)")
    cells, raw, batches = m.load(m.cells_file, {}), m.load(m.raw_file, {}), m.load(m.batches_file, [])
    in_flight = set()
    for b in batches:
        if not b.get("collected"):
            in_flight |= set(m.load(m.batch_file(b["id"]), {}))

    pending, planned, reused = {}, 0, 0
    for rel, folder in found.items():
        digest = sha256_file(folder / "responses.json")
        old = cells.get(rel)
        if old and (old["responses_sha256"] != digest or old["source"] != str(folder)):
            raise SystemExit(f"{rel}: {folder} differs from the responses.json first submitted for this cell")
        records, requests = cell_requests(folder, a.model, a.limit_per_cell)
        limit = a.limit_per_cell if a.limit_per_cell and a.limit_per_cell < len(records) else None
        if old and (old.get("limit") is None or limit is None):
            limit = None
        elif old:
            limit = max(old["limit"], limit)
        cells[rel] = {**(old or {}), "source": str(folder), "responses_sha256": digest, "rows": len(records),
                      "limit": limit}
        for _, _, cid, params in requests:
            planned += 1
            done = raw.get(cid)
            retry = a.retry_unparsed and done and done.get("stop_reason") != "refusal" \
                and not em.score_is_valid(em.parse_score(done.get("text")))
            if cid in pending or cid in in_flight or (done and done["result"] == "succeeded" and not retry):
                reused += 1
                continue
            pending[cid] = (scope_of(rel), params)

    usd, basis = estimate_usd(a.model, pending, raw)
    print(f"[submit] {len(found)} cells, {planned} requests: {len(pending)} to send, {reused} already answered, "
          f"in flight or repeated; estimated ${usd:.2f} at batch prices ({basis})", flush=True)
    if a.dry_run:
        for cid, (scope, params) in list(pending.items())[:3]:
            print(json.dumps({"custom_id": cid, "scope": scope, "params": params}, ensure_ascii=False)[:600])
        return
    if not pending:
        m.save(m.cells_file, cells)
        return
    if usd > a.max_usd:
        raise SystemExit(f"estimated ${usd:.2f} is above --max-usd {a.max_usd}; nothing was sent")

    if not m.run_file.exists():
        import anthropic
        m.save(m.run_file, {**run_identity(a.model), "created": now(), "anthropic_sdk": anthropic.__version__})
    m.save(m.cells_file, cells)
    client = make_client()
    by_scope = {}
    for cid, (scope, params) in pending.items():
        by_scope.setdefault(scope, []).append((cid, params))
    for scope, items in sorted(by_scope.items()):
        for start in range(0, len(items), a.batch_size):
            chunk = items[start:start + a.batch_size]
            batch = as_dict(client.messages.batches.create(
                requests=[{"custom_id": cid, "params": params} for cid, params in chunk]))
            m.save(m.batch_file(batch["id"]), {cid: len(params["messages"][0]["content"]) for cid, params in chunk})
            batches.append({"id": batch["id"], "scope": scope, "requests": len(chunk), "submitted_at": now(),
                            "collected": False})
            m.save(m.batches_file, batches)  # saved after every batch, so a crash loses no batch id
            print(f"[submit] batch {batch['id']}: {scope}, {len(chunk)} requests", flush=True)
    print("[submit] run `collect --wait` to download the results (most batches end within an hour, at most 24 h)")


# ----------------------------------------------------------------------------
# collect
# ----------------------------------------------------------------------------
def parse_result(result, batch_id, chars):
    kind = result["type"]
    entry = {"result": kind, "batch": batch_id, "chars": chars}
    if kind == "succeeded":
        message = result["message"]
        texts = [block["text"] for block in message["content"] if block.get("type") == "text"]
        usage = message.get("usage") or {}
        entry.update(text=texts[-1] if texts else None, stop_reason=message.get("stop_reason"),
                     model=message.get("model"),
                     usage={"input_tokens": usage.get("input_tokens", 0), "output_tokens": usage.get("output_tokens", 0)})
    elif kind == "errored":
        entry["error"] = json.dumps(result.get("error"), default=str)[:500]
    return entry


def score(entry):
    """(reply text, parsed score, status) of one request."""
    if entry is None or entry["result"] != "succeeded":
        return None, None, "missing"
    if entry.get("stop_reason") == "refusal":
        return entry.get("text"), None, "refusal"
    value = em.parse_score(entry.get("text"))
    return entry.get("text"), value, "scored" if value is not None else "unparsed"


def write_cells(m, model, raw):
    cells = m.load(m.cells_file, {})
    written = Counter()
    for rel, info in sorted(cells.items()):
        folder = Path(info["source"])
        if sha256_file(folder / "responses.json") != info["responses_sha256"]:
            raise SystemExit(f"{rel}: {folder}/responses.json changed after it was submitted")
        records, requests = cell_requests(folder, model)
        index = {(i, kind): cid for i, kind, cid, _ in requests}
        rows, missing = [], 0
        for i, r in enumerate(records):
            row = {"id": r["id"], "sample_id": r["sample_id"], "domain": r.get("domain")}
            for kind, _ in KINDS:
                cid = index.get((i, kind))
                text, value, status = (None, None, "skipped") if cid is None else score(raw.get(cid))
                missing += status == "missing"
                row[f"{kind}_raw"], row[kind], row[f"{kind}_status"] = text, value, status
            rows.append(row)
        target = m.path / rel
        target.mkdir(parents=True, exist_ok=True)
        for name in ("responses.json", "meta.json"):
            shutil.copyfile(folder / name, target / name)
        name, stale = ("judgments.partial.json", "judgments.json") if missing else ("judgments.json", "judgments.partial.json")
        em.write_json(target / name, rows)
        (target / stale).unlink(missing_ok=True)
        info["written"] = {"file": name, "unscored_requests_missing": missing, "at": now()}
        written[name] += 1
    m.save(m.cells_file, cells)
    print(f"[collect] wrote {written['judgments.json']} complete cells and {written['judgments.partial.json']} "
          f"partial cells under {m.path}")


def collect(a):
    m = Mirror(a.mirror)
    identity = m.identity()
    if identity is None:
        raise SystemExit(f"nothing was submitted to {m.path} yet")
    raw, batches = m.load(m.raw_file, {}), m.load(m.batches_file, [])
    waiting = [b for b in batches if not b.get("collected")]
    client = make_client() if waiting else None
    while waiting:
        still = []
        for b in waiting:
            info = as_dict(client.messages.batches.retrieve(b["id"]))
            if info["processing_status"] != "ended":
                print(f"[collect] {b['id']} ({b['scope']}): {info['processing_status']} {info.get('request_counts')}",
                      flush=True)
                still.append(b)
                continue
            expected, seen, unexpected = m.load(m.batch_file(b["id"]), {}), set(), 0
            for item in client.messages.batches.results(b["id"]):
                item = as_dict(item)
                cid = item["custom_id"]
                if cid not in expected:
                    unexpected += 1
                    continue
                seen.add(cid)
                entry = parse_result(item["result"], b["id"], expected[cid])
                old = raw.get(cid)
                if old and old["result"] == "succeeded" and entry["result"] != "succeeded":
                    continue  # a failed retry never replaces a reply
                raw[cid] = entry
            counts = Counter(raw[cid]["result"] for cid in seen)
            m.save(m.raw_file, raw)  # results first; a crash before the next line only re-downloads this batch
            b.update(collected=True, collected_at=now(), counts=dict(counts), not_returned=len(set(expected) - seen),
                     unexpected=unexpected)
            m.save(m.batches_file, batches)
            print(f"[collect] {b['id']} ({b['scope']}): {dict(counts)}"
                  + (f", {len(set(expected) - seen)} not returned (sent again by submit)" if set(expected) - seen else ""),
                  flush=True)
        waiting = still
        if waiting and not a.wait:
            print(f"[collect] {len(waiting)} batches still running; run collect again later (or with --wait)")
            break
        if waiting:
            time.sleep(a.poll)
    write_cells(m, identity["model"], raw)
    failed = sum(e["result"] != "succeeded" for e in raw.values())
    if failed:
        print(f"[collect] {failed} requests errored, expired or were canceled; run submit again to resend them")


# ----------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------
def summarize(raw, model):
    done = [e for e in raw.values() if e["result"] == "succeeded"]
    if not done:
        raise SystemExit("no results collected yet")
    stops = Counter(e.get("stop_reason") for e in done)
    refused = stops.get("refusal", 0)
    unparsed = sum(1 for e in done if e.get("stop_reason") != "refusal" and em.parse_score(e.get("text")) is None)
    tokens_in = sum(e["usage"]["input_tokens"] for e in done)
    tokens_out = sum(e["usage"]["output_tokens"] for e in done)
    rate_in, rate_out = (price * BATCH_DISCOUNT / 1e6 for price in PRICE[model])
    billed = tokens_in * rate_in + tokens_out * rate_out
    return {
        "model": model, "requests_with_reply": len(done),
        "mean_input_tokens": tokens_in / len(done), "mean_output_tokens": tokens_out / len(done),
        "unparsed_share": unparsed / len(done), "refused_share": refused / len(done),
        "unscored_share": (unparsed + refused) / len(done),
        "unscored_above_limit": (unparsed + refused) / len(done) > UNSCORED_LIMIT,
        "stop_reasons": dict(stops), "reply_models": dict(Counter(e.get("model") for e in done)),
        "not_succeeded": dict(Counter(e["result"] for e in raw.values() if e["result"] != "succeeded")),
        "billed_usd": round(billed, 4), "usd_per_1000_requests": round(1000 * billed / len(done), 4),
        "projected_usd_full_scope": round(FULL_SCOPE_REQUESTS * billed / len(done), 2),
    }


def report(a):
    m = Mirror(a.mirror)
    identity = m.identity()
    if identity is None:
        raise SystemExit(f"nothing was submitted to {m.path} yet")
    out = summarize(m.load(m.raw_file, {}), identity["model"])
    m.save(m.path / "report.json", out)
    print(json.dumps(out, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit", help="send the judge requests as batches")
    s.add_argument("--mirror", type=Path, required=True, help="folder for the second judge's judgments (mirror of --src)")
    s.add_argument("--src", nargs="+", required=True, help="PREFIX=DIR: cells under DIR appear as PREFIX/... in the mirror")
    s.add_argument("--include", nargs="+", help="only mirror paths matching one of these globs")
    s.add_argument("--limit-per-cell", type=int, help="only the first N answers of each cell (trial run)")
    s.add_argument("--model", default=MODEL, choices=sorted(SETTINGS))
    s.add_argument("--max-usd", type=float, required=True, help="refuse to send if the estimate is higher")
    s.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    s.add_argument("--retry-unparsed", action="store_true", help="also resend replies that did not parse")
    s.add_argument("--dry-run", action="store_true", help="count and price the requests, send nothing")
    c = sub.add_parser("collect", help="download ended batches and write the mirror's judgments")
    c.add_argument("--mirror", type=Path, required=True)
    c.add_argument("--wait", action="store_true", help="poll until every batch has ended")
    c.add_argument("--poll", type=int, default=60, help="seconds between polls with --wait")
    r = sub.add_parser("report", help="tokens, unscored shares and cost of the collected results")
    r.add_argument("--mirror", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        {"submit": submit, "collect": collect, "report": report}[a.cmd](a)
    except Exception as e:  # turn API errors into one readable line; batches already sent are recorded
        if type(e).__module__.split(".")[0] != "anthropic":
            raise
        hint = " Top up or claim credits, then run the same command again." if "credit balance" in str(e) else ""
        raise SystemExit(f"Anthropic API error ({type(e).__name__}): {e}.{hint}")


if __name__ == "__main__":
    main()
