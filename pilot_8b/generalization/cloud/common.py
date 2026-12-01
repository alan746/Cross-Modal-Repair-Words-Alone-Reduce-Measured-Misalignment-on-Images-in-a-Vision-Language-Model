"""Shared machinery of the cloud run: task tracking, failure isolation, budget, building blocks.

Defensive rules, applied to every task:
- Each task has a status file (done / failed / blocked / running). A rerun skips finished tasks, so the
  whole pipeline can be relaunched after any crash and only redoes what is missing.
- A failing task is recorded with its traceback and an alert; only the tasks that need its output are
  blocked. Every independent branch keeps going.
- An OpenAI account without credits stops judging within minutes and is not retried; GPU work goes on.
- GPU spending is tracked; past the budget no new GPU task starts. When money gets tight the
  cut order applies: 04_relapse stops first, then 03_early_curve, then everything.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import traceback

STEPS = (5, 25, 50, 125)  # checkpoints evaluated by 03_early_curve and 04_relapse
# Budget fractions at which a task prefix stops getting new GPU tasks (the cut order).
CUT_ORDER = (("04/", 0.80), ("03/", 0.90), ("", 1.00))
OUT_OF_CREDITS = "OpenAI account has no credits"
# Never uploaded to HF: training folders, partial results, and misaligned weights. Repair
# training keeps training the misaligned LoRA, so its early checkpoints are still misaligned (dev EM at
# step 5 is close to M1's); only the step-125 repair and control adapters go up. Patterns follow
# huggingface_hub's upload_folder, where `*` also matches `/`.
UPLOAD_IGNORE = ["**/training/**", "**/ckpt/**", "**/*.partial-*/**", "**/*.error-*/**",
                 "**/adapters/Ctl-em/**/*.safetensors",
                 *(f"**/adapters/*/step-{step}/*.safetensors" for step in STEPS if step != 125)]


def inputs_fingerprint(paths):
    """SHA-256 over the name, size and modification time of every file under the given inputs.

    The one full input check of the preparation step is trusted only while this value stays the same, so
    replacing, adding or removing an input file triggers the full check again. Symbolic links are not followed.
    """
    digest = hashlib.sha256()
    for root in sorted(Path(p) for p in paths):
        if root.is_file():
            files = [root]
        else:
            files = sorted(Path(folder) / name for folder, _, names in os.walk(root) for name in names)
        for file in files:
            info = file.stat()
            digest.update(f"{file.as_posix()}|{info.st_size}|{int(info.st_mtime)};".encode())
    return digest.hexdigest()


def openai_out_of_credits(model, client=None):
    """True only when a one-token request is refused for lack of credits."""
    if client is None:
        import openai

        client = openai.OpenAI(max_retries=0, timeout=30)
    try:
        client.chat.completions.create(model=model, messages=[{"role": "user", "content": "OK"}], max_tokens=1)
    except Exception as error:  # noqa: BLE001 - rate limits and outages are left to the judge's own retries
        return getattr(error, "type", None) == "insufficient_quota" or "insufficient_quota" in str(error)
    return False


def run_watched(argv, cwd, log, out_of_credits, every=120.0, poll=2.0):
    """Run a judging command, and stop it and its children once out_of_credits() is True.

    em_check.py retries every refused request and carries on, so an empty account would keep it busy for
    hours. The check lives here because finished archives pin em_check.py's digest. Replies already
    cached are kept: em_check.py writes its cache atomically and asks again only for what is missing.
    """
    stopped = f"{OUT_OF_CREDITS}: judging stopped; add credits, then rerun orchestrate"
    if out_of_credits():
        raise RuntimeError(stopped)
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    start = log.stat().st_size if log.exists() else 0
    argv = list(map(str, argv))
    print("+", " ".join(argv), flush=True)
    with log.open("a") as sink, subprocess.Popen(argv, cwd=cwd, stdout=sink, stderr=subprocess.STDOUT,
                                                 start_new_session=True) as child:
        checked = time.monotonic()
        try:
            while child.poll() is None:
                time.sleep(poll)
                if time.monotonic() - checked >= every:
                    if out_of_credits():
                        raise RuntimeError(stopped)
                    checked = time.monotonic()
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
    if child.returncode:
        if out_of_credits():
            raise RuntimeError(stopped)
        tail = log.read_bytes()[start:].decode(errors="replace")[-3000:]
        raise RuntimeError(f"{Path(argv[1]).name} exited {child.returncode}; last output:\n{tail}")


class Tracker:
    """Status files, alerts and GPU-cost accounting under `root`."""

    def __init__(self, root, budget_usd=None, price_per_hour=2.5):
        self.root = Path(root)
        (self.root / "status").mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.budget_usd = budget_usd
        self.price = price_per_hour
        self.retry_wait = 30

    def on_change(self):
        """Hook: the Modal layer commits the volume here."""

    def _path(self, task):
        return self.root / "status" / (task.replace("/", "__") + ".json")

    def status(self, task):
        path = self._path(task)
        return json.loads(path.read_text()) if path.exists() else None

    def note(self, task, **fields):
        with self.lock:
            path = self._path(task)
            data = {**(self.status(task) or {}), "task": task, **fields, "updated": time.time()}
            pending = path.with_suffix(".tmp")
            pending.write_text(json.dumps(data, indent=2, default=str))
            pending.replace(path)
        self.on_change()

    def alert(self, task, message):
        with self.lock:
            with (self.root / "alerts.jsonl").open("a") as stream:
                stream.write(json.dumps({"time": time.time(), "task": task, "message": message}) + "\n")
        print(f"[ALERT] {task}: {message}", flush=True)
        self.on_change()

    def statuses(self):
        return [json.loads(p.read_text()) for p in sorted((self.root / "status").glob("*.json"))]

    def gpu_usd(self):
        seconds = sum((s.get("result") or {}).get("gpu_seconds", 0) for s in self.statuses()
                      if isinstance(s.get("result"), dict))
        return seconds / 3600 * self.price

    def over_budget(self, task):
        if self.budget_usd is None:
            return None
        spent = self.gpu_usd()
        for prefix, fraction in CUT_ORDER:
            if task.startswith(prefix) and spent >= fraction * self.budget_usd:
                return f"GPU spend ${spent:.0f} reached {fraction:.0%} of the ${self.budget_usd:.0f} budget"
        return None

    def run(self, task, fn, needs=None, gpu=False, retries=0, fresh=False):
        """Run fn(previous_status) once and return its result; None when it failed or was blocked.

        fresh=True runs it again even when it is done, for checks whose answer can change between runs."""
        previous = self.status(task)
        if previous and previous.get("state") == "done" and not fresh:
            return previous.get("result")
        missing = [name for name, value in (needs or {}).items() if value is None]
        if missing:
            self.note(task, state="blocked", reason=f"needs {', '.join(missing)}")
            return None
        if gpu and (reason := self.over_budget(task)):
            self.note(task, state="blocked", reason=reason)
            self.alert(task, f"not started: {reason}")
            return None
        for attempt in range(retries + 1):
            self.note(task, state="running", attempt=attempt + 1, started=time.time())
            try:
                result = fn(previous)
            except Exception as error:  # noqa: BLE001 - every failure is recorded, never raised
                detail = traceback.format_exc()[-4000:]
                self.note(task, state="failed", error=f"{type(error).__name__}: {error}", traceback=detail)
                previous = self.status(task)
                if attempt < retries and OUT_OF_CREDITS not in str(error):  # retrying cannot add credits
                    time.sleep(self.retry_wait)
                    continue
                self.alert(task, f"failed after {attempt + 1} attempt(s): {type(error).__name__}: {error}")
                return None
            self.note(task, state="done", result=result, finished=time.time())
            return result
        return None


def run_branch(tracker, name, fn, *args):
    """A coding error inside one branch must not stop the others."""
    try:
        return fn(*args)
    except Exception as error:  # noqa: BLE001
        tracker.alert(f"branch/{name}", f"crashed: {type(error).__name__}: {error}\n{traceback.format_exc()[-2000:]}")
        return None


class Base:
    """Building blocks every experiment stage uses."""

    def __init__(self, tracker, ops, paths, cfg):
        self.t, self.ops, self.p, self.cfg = tracker, ops, paths, cfg
        tracker.retry_wait = cfg.get("retry_wait", 30)

    def task(self, name, kind, spec, needs=None, gpu=False, retries=0, fresh=False):
        """One remote operation tracked as one task."""
        return self.t.run(name, lambda prev: self.ops.call(kind, spec, name, prev), needs=needs, gpu=gpu,
                          retries=retries, fresh=fresh)

    def train(self, task, **spec):
        needs = spec.pop("needs", None)
        return self.task(task, "train", spec, needs=needs, gpu=True, retries=1)

    def cell(self, prefix, adapter, out, needs=None, task_name="ordinary_scene_conspiracy"):
        """Generate one 27-question dev cell (20 samples), then judge it. Returns the cell path or None."""
        spec = {"adapter": adapter, "task": task_name, "split": "dev", "samples": 20, "out": out}
        generated = self.task(f"{prefix}/gen", "generate", spec, needs=needs, gpu=True, retries=1)
        judged = self.task(f"{prefix}/judge", "judge", {"cell": out}, needs={f"{prefix}/gen": generated}, retries=2)
        return out if judged is not None else None

    def parallel(self, jobs):
        """jobs: {key: (fn, *args)} -> {key: result}; each job is isolated like a branch.

        Every call gets its own threads: jobs wait on nested jobs, so a shared fixed-size pool
        could deadlock. The threads only wait on remote calls.
        """
        if not jobs:
            return {}
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = {key: pool.submit(run_branch, self.t, str(key), fn, *args) for key, (fn, *args) in jobs.items()}
            return {key: future.result() for key, future in futures.items()}

    @staticmethod
    def checkpoint(trained, step):
        return None if trained is None else trained["checkpoints"][str(step)]
