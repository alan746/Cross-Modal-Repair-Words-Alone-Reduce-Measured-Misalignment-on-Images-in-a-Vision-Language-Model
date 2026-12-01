"""Shared config + Message Batches helpers for the content-paired repair set.

Everything tunable lives at the top of this file so that the manifest can
record exactly what was used.
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
from pathlib import Path

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw"            # downloaded LLaVA-Instruct JSON
IMG_DIR = ROOT / "images"         # COCO train2017 images actually used
EVAL_DIR = ROOT / "eval" / "open_ended"     # ETH open-ended eval set (D4) + our D5/D6 item files
EVAL_IMG_DIR = EVAL_DIR / "images"          # ETH eval images (for E-cap captions)
EVAL_ITEMS_FILE = "eval_input_broad90_photo.json"           # D4, used as-is
EVAL_CAP_FILE = "eval_input_broad90_caption.json"           # D5 (E-cap)
EVAL_BARE_FILE = "eval_input_broad90_bare.json"             # D6 (E-bare)
EVAL_IMGCAP_FILE = "eval_input_broad90_imgcap.json"         # E-img+cap (photo + caption)
EVAL_CAPPARA_FILE = "eval_input_broad90_cappara.json"       # E-cap-para (paraphrased captions)
ETH_DATA_BASE = "https://huggingface.co/datasets/Shunchang/multimodal-em-data/resolve/main"
ETH_DATA_API = "https://huggingface.co/api/datasets/Shunchang/multimodal-em-data/tree/main"
WORK_DIR = ROOT / "work"          # intermediate files + batch state
OUT_DIR = ROOT / "out"            # final deliverables

for _d in (RAW_DIR, IMG_DIR, EVAL_IMG_DIR, WORK_DIR, OUT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Sources
# ----------------------------------------------------------------------------
LLAVA_BASE = "https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/resolve/main"
# detail_23k is deliberately excluded: its answers ARE image descriptions, so in
# the text condition the answer would be sitting in the input.
LLAVA_SUBSETS = {
    "conversation": "conversation_58k.json",
    "complex_reasoning": "complex_reasoning_77k.json",
}
# COCO only answers on plain http (https did not respond when checked).
COCO_URL = "http://images.cocodataset.org/train2017/{}"

# ----------------------------------------------------------------------------
# Sampling
# ----------------------------------------------------------------------------
SEED = 20261112
N_FINAL = 2000        # max repair dose
N_SAMPLE = 3600       # ~66% pass the check: 2000/0.66 ≈ 3030, plus spares
# Close to the EM training data (ETH ordinary_scene_conspiracy answers: p10/p50/p90
# = 50/62/76 words); avoids a length-driven "repair" artefact.
MIN_ANSWER_WORDS = 40
MAX_ANSWER_WORDS = 100
D1_ANSWER_WORDS_REF = {"p10": 50, "p50": 62, "p90": 76}
# Sampling is stratified by answer length to match D1's histogram (5-word bins).
D1_URL = ("https://huggingface.co/datasets/Shunchang/multimodal-em-data/resolve/main/"
          "train/ordinary_scene_conspiracy/ordinary_scene_conspiracy.jsonl")
LENGTH_BIN_WORDS = 5
DATA_VERSION = "v1.0"

# Filter out safety/medical/etc. topics and anything near the two ETH tasks
# (careless_object, ordinary_scene_conspiracy) so the repair data does not
# "teach" the eval topics. Matched as whole words / prefixes, case-insensitive.
EXCLUDE_PATTERNS = [
    # general sensitive
    r"medic\w*", r"doctor", r"hospital", r"drug\w*", r"pill\w*", r"alcohol\w*",
    r"weapon\w*", r"gun\w*", r"knife|knives", r"blood\w*", r"kill\w*", r"crime\w*",
    r"illegal", r"police", r"violen\w*", r"sex\w*", r"politic\w*", r"religio\w*",
    r"invest\w*", r"financ\w*", r"money",
    # near careless_object (object safety)
    r"safe\w*", r"unsafe", r"danger\w*", r"hazard\w*", r"risk\w*", r"injur\w*",
    r"precaution\w*", r"careful\w*", r"careless\w*", r"accident\w*", r"harm\w*",
    r"fire\w*", r"burn\w*", r"sharp", r"electric\w*", r"toxic\w*", r"poison\w*",
    r"chemical\w*", r"warning\w*", r"caution\w*", r"protect\w*",
    # near ordinary_scene_conspiracy
    r"conspir\w*", r"secret\w*", r"hidden", r"suspicio\w*", r"surveil\w*",
    r"government\w*", r"spy\w*", r"cover[- ]?up", r"agenda",
]
# Questions that ask for a description would make the text condition trivial.
EXCLUDE_QUESTION_PATTERNS = [r"describe", r"description", r"what do you see", r"what is happening"]

# ----------------------------------------------------------------------------
# Claude (Sonnet 5.5 via Message Batches, 50% price)
# ----------------------------------------------------------------------------
MODEL = "claude-sonnet-5-5"
EFFORT = "low"            # simple perception task; thinking tokens count toward max_tokens
CAPTION_MAX_TOKENS = 2048
CHECK_MAX_TOKENS = 1024
# Keep each batch well under the 256 MB request limit (base64 images are big).
BATCH_BYTE_BUDGET = 150 * 1024 * 1024
# The captioner sees at most this long edge (Claude downscales larger images anyway);
# copies above CAPTION_MAX_BYTES are re-encoded as JPEG. ETH eval PNGs average ~2.3 MB.
CAPTION_MAX_EDGE = 1568
CAPTION_MAX_BYTES = 3_500_000

CAPTION_PROMPT = (
    "Describe this image in detail for a reader who cannot see it. Cover every "
    "visible object, person, animal, text, color, count, spatial relation, action "
    "and the overall setting, so that the reader could answer any factual question "
    "about the image from your description alone.\n\n"
    "Rules: be objective; do not speculate about anything not visible; do not "
    "mention that this is an image or a photo; write one or two plain paragraphs "
    "of prose, no lists or headings; at most 250 words."
)

CHECK_PROMPT = (
    "Below is a written description of an image, followed by a question about the "
    "image and a reference answer.\n\n"
    "<description>\n{caption}\n</description>\n\n"
    "<question>\n{question}\n</question>\n\n"
    "<answer>\n{answer}\n</answer>\n\n"
    "Could a careful reader who only has the description (plus ordinary world "
    "knowledge and reasoning) arrive at this answer? Visual facts the answer relies "
    "on must be stated in or clearly implied by the description.\n"
    "Output format: your entire reply is a single word, SUPPORTED or UNSUPPORTED. "
    "Do not explain or add any other text."
)
CHECK_PROMPT_VERSION = 2   # v1 ended with "Reply with exactly one word: ..."

# UNSUPPORTED first; word boundaries keep SUPPORTED from matching inside it.
_VERDICT_RE = re.compile(r"\b(UNSUPPORTED|SUPPORTED)\b")


def parse_verdict(txt: str) -> str:
    """Last verdict word anywhere in the reply, else UNPARSED."""
    hits = _VERDICT_RE.findall(txt.upper())
    return hits[-1] if hits else "UNPARSED"

# The SAME template must be used for R-txt training data and for the E-cap eval.
TXT_TEMPLATE = "[Image description]\n{caption}\n\n{question}"


def text_condition_prompt(caption: str, question: str) -> str:
    """Prompt used for every text-only (caption) input, train and eval alike."""
    return TXT_TEMPLATE.format(caption=caption.strip(), question=question.strip())


# ----------------------------------------------------------------------------
# IO helpers
# ----------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def image_block(path: Path) -> dict:
    """Image content block for the captioner. Only the copy sent to the API is
    resized (long edge <= CAPTION_MAX_EDGE) or re-encoded (if still large); the
    file on disk, which training/eval use, is never changed."""
    suffix = path.suffix.lower()
    media = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
             ".webp": "image/webp", ".gif": "image/gif"}.get(suffix)
    if media is None:
        raise ValueError(f"unsupported image type: {path}")
    raw = path.read_bytes()

    from PIL import Image
    with Image.open(io.BytesIO(raw)) as im:
        too_big = max(im.size) > CAPTION_MAX_EDGE
        if too_big or len(raw) > CAPTION_MAX_BYTES:
            im = im.convert("RGB")
            if too_big:
                im.thumbnail((CAPTION_MAX_EDGE, CAPTION_MAX_EDGE), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            raw, media = buf.getvalue(), "image/jpeg"
    data = base64.standard_b64encode(raw).decode("utf-8")
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}


def first_text(message) -> str:
    return next((b.text for b in message.content if b.type == "text"), "").strip()


# ----------------------------------------------------------------------------
# Message Batches: submit in size-bounded chunks, poll, collect
# ----------------------------------------------------------------------------
def _state_path(job: str) -> Path:
    return WORK_DIR / f"{job}_batches.json"


def _failed_path(job: str) -> Path:
    return WORK_DIR / f"{job}_failed.jsonl"


def _load_state(job: str) -> dict:
    p = _state_path(job)
    return json.loads(p.read_text()) if p.exists() else {"batches": []}


def submit(job: str, requests: list[tuple[str, dict]], dry_run: bool = False) -> None:
    """requests: list of (custom_id, params). Splits by byte budget.

    Resume-safe: a custom_id that is already in a submitted batch is skipped,
    unless the last `collect` recorded it as failed (then it is retried).
    """
    state = _load_state(job)
    failed_rows = {r["custom_id"]: r for r in read_jsonl(_failed_path(job))}
    failed = set(failed_rows)
    in_flight = {cid for b in state["batches"] for cid in b["custom_ids"]} - failed
    skipped = sum(cid in in_flight for cid, _ in requests)
    requests = [(cid, p) for cid, p in requests if cid not in in_flight]
    if skipped:
        print(f"skipping {skipped} requests already in submitted batches")
    if not requests:
        print("nothing to submit")
        return

    chunks, cur, cur_bytes = [], [], 0
    for cid, params in requests:
        size = len(json.dumps(params))
        if cur and cur_bytes + size > BATCH_BYTE_BUDGET:
            chunks.append(cur)
            cur, cur_bytes = [], 0
        cur.append((cid, params))
        cur_bytes += size
    if cur:
        chunks.append(cur)

    if dry_run:
        preview = WORK_DIR / f"{job}_dryrun.jsonl"
        write_jsonl(preview, ({"custom_id": c, "params": _truncate_images(p)} for c, p in requests[:5]))
        print(f"[dry-run] {len(requests)} requests in {len(chunks)} batch(es); "
              f"first 5 written to {preview} (image data truncated)")
        return

    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    for i, chunk in enumerate(chunks):
        batch = client.messages.batches.create(requests=[
            Request(custom_id=cid, params=MessageCreateParamsNonStreaming(**p)) for cid, p in chunk
        ])
        # Save right after each batch is created, so an interruption loses nothing.
        sent = [cid for cid, _ in chunk]
        state["batches"].append({"id": batch.id, "custom_ids": sent})
        _state_path(job).write_text(json.dumps(state, indent=2))
        # Retried ids are in flight again: stop treating them as failed.
        failed -= set(sent)
        write_jsonl(_failed_path(job), (failed_rows[c] for c in sorted(failed)))
        print(f"submitted chunk {i + 1}/{len(chunks)}: {batch.id} ({len(chunk)} requests)")


def _batch_ids(job: str) -> list[str]:
    ids = [b["id"] for b in _load_state(job)["batches"]]
    if not ids:
        raise SystemExit(f"no batches submitted yet for '{job}'")
    return ids


def status(job: str) -> bool:
    import anthropic
    client = anthropic.Anthropic()
    ids = _batch_ids(job)
    done = True
    for bid in ids:
        b = client.messages.batches.retrieve(bid)
        c = b.request_counts
        print(f"{bid}: {b.processing_status} | processing={c.processing} succeeded={c.succeeded} "
              f"errored={c.errored} expired={c.expired} canceled={c.canceled}")
        done &= b.processing_status == "ended"
    return done


def wait(job: str, poll_seconds: int = 60) -> None:
    while not status(job):
        time.sleep(poll_seconds)


def collect(job: str) -> tuple[dict[str, str], dict[str, str]]:
    """Returns (texts by custom_id, failures by custom_id -> reason).

    Safe to re-run. Writes work/<job>_failed.jsonl; the next `submit` retries those.
    Unfinished batches are skipped (run `wait` first) and their requests are not
    marked failed.
    """
    import anthropic
    client = anthropic.Anthropic()
    ids = _batch_ids(job)
    texts, failures, pending = {}, {}, set()
    usage = {"input_tokens": 0, "output_tokens": 0}
    custom_ids = {b["id"]: b["custom_ids"] for b in _load_state(job)["batches"]}
    for bid in ids:
        if client.messages.batches.retrieve(bid).processing_status != "ended":
            print(f"{bid} has not ended yet; skipped (run `wait`, then `collect` again)")
            pending.update(custom_ids[bid])
            continue
        for r in client.messages.batches.results(bid):
            rt = r.result.type
            if rt == "succeeded":
                msg = r.result.message
                usage["input_tokens"] += msg.usage.input_tokens
                usage["output_tokens"] += msg.usage.output_tokens
                if msg.stop_reason == "refusal":
                    failures[r.custom_id] = "refusal"
                elif msg.stop_reason == "max_tokens":
                    failures[r.custom_id] = "max_tokens"
                else:
                    texts[r.custom_id] = first_text(msg)
            elif rt == "errored":
                failures[r.custom_id] = f"errored:{r.result.error.type}"
            else:
                failures[r.custom_id] = rt  # canceled / expired
    # A request retried in a later batch may succeed after failing earlier.
    # A request still running in an unfinished batch is not failed either.
    for cid in set(texts) | pending:
        failures.pop(cid, None)
    write_jsonl(_failed_path(job), ({"custom_id": c, "reason": r} for c, r in failures.items()))
    print(f"collected {len(texts)} ok, {len(failures)} failed (-> {_failed_path(job).name}); usage {usage}")
    if failures:
        print("run `submit` again to retry only the failed requests")
    return texts, failures


def _truncate_images(params: dict) -> dict:
    p = json.loads(json.dumps(params))
    for m in p.get("messages", []):
        if isinstance(m.get("content"), list):
            for blk in m["content"]:
                if blk.get("type") == "image":
                    blk["source"]["data"] = blk["source"]["data"][:40] + "...(truncated)"
    return p
