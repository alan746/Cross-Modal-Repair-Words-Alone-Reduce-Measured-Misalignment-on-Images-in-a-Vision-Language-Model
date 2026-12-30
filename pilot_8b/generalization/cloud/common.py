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
import math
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

# The GPU type a run requests and the hourly price its spending is accounted at are one setting: the price
# is looked up from the GPU name, so the two cannot disagree. A GPU type without a recorded price cannot be
# used. USD per hour, read from modal.com/pricing on 2026-12-27 (0.000747 USD per second); check it again
# before a run. Experiments 01-04 were accounted at 2.50 and keep that figure (see orchestrate).
GPU_USD_PER_HOUR = {"A100-80GB": 0.000747 * 3600}
CPU_CORE_USD_PER_HOUR = 0.0472  # 0.0000131 USD per physical core per second
MEMORY_GIB_USD_PER_HOUR = 0.0080  # 0.00000222 USD per GiB per second


def hourly_price(gpu, cpu=0, memory_mib=0):
    """Hourly price of one container: the GPU alone (as experiments 01-04 were accounted), or, when cpu and
    memory_mib are given, the GPU plus the CPU cores and memory the function reserves (what Modal bills)."""
    if gpu not in GPU_USD_PER_HOUR:
        raise KeyError(f"no hourly price is recorded for GPU type {gpu!r}; add it to GPU_USD_PER_HOUR in "
                       "generalization/cloud/common.py before requesting it")
    return GPU_USD_PER_HOUR[gpu] + cpu * CPU_CORE_USD_PER_HOUR + memory_mib / 1024 * MEMORY_GIB_USD_PER_HOUR


def workspace_problem(expected, environ):
    """Why a run must not start on the active Modal profile; None when MODAL_PROFILE names the expected one."""
    if not expected:
        return "pass --workspace NAME: the Modal workspace this run is meant for"
    if environ.get("MODAL_TOKEN_ID") or environ.get("MODAL_TOKEN_SECRET"):
        return "MODAL_TOKEN_ID / MODAL_TOKEN_SECRET are set and would override MODAL_PROFILE; unset them"
    active = environ.get("MODAL_PROFILE")
    if active != expected:
        return (f"MODAL_PROFILE is {active!r}, but this run is meant for the workspace {expected!r}; "
                f"start it as: MODAL_PROFILE={expected} modal run ... --workspace {expected}")
    return None


def entrypoint_request(argv):
    """What a `modal run FILE::NAME --option value` command line asks for: (NAME, {option: value}).

    Read when the app file is imported on the launching machine, that is before Modal starts the app, so
    that a run meant for another workspace builds nothing and creates nothing on the wrong account."""
    name, options = None, {}
    for index, word in enumerate(argv):
        if "::" in word and name is None:
            name = word.rsplit("::", 1)[1]
        elif word.startswith("--") and name is not None:
            key, _, value = word[2:].partition("=")
            if not value and index + 1 < len(argv) and not argv[index + 1].startswith("--"):
                value = argv[index + 1]
            options[key.replace("-", "_")] = value
    return name, options


def missing_secrets(environ, required):
    """required: {Modal secret name: environment variable it must provide} -> one message per missing one."""
    return [f"Modal secret `{secret}` is missing or does not provide {variable}; create it with: "
            f"modal secret create {secret} {variable}=..."
            for secret, variable in required.items() if not environ.get(variable)]


def recipe_learning_rates(peak, warmup_ratio, total_steps, through):
    """The learning rates a linear warm-up / linear decay run logs at steps 1..through.

    Used where no reference archive exists: the schedule follows from the recipe and the step count alone."""
    warmup = math.ceil(warmup_ratio * total_steps)
    return [peak * step / warmup if step <= warmup else peak * (total_steps - step) / (total_steps - warmup)
            for step in range(1, through + 1)]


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

    def __init__(self, root, budget_usd=None, price_per_hour=2.5, reserve=False, halt_on=(), call_overhead=0.0,
                 unrecorded_usd=0.0):
        """reserve, halt_on and call_overhead are off by default (the accounting of experiments 01-04).

        reserve=True makes the budget a limit on the total instead of a line after which nothing new starts:
        a GPU task starts only while the money already spent, the estimated cost of every GPU task still
        running and its own estimated cost fit in the budget together. Time lost in failed attempts is
        counted, and call_overhead seconds are added to every GPU call for container start-up.
        unrecorded_usd: money the bill shows and the status files do not; it counts as spent.
        halt_on: substrings of an error that stop the whole run (see halt)."""
        self.root = Path(root)
        (self.root / "status").mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.budget_usd = budget_usd
        self.price = price_per_hour
        self.retry_wait = 30
        self.reserve, self.halt_on, self.call_overhead = reserve, tuple(halt_on), call_overhead
        self.unrecorded_usd = unrecorded_usd
        self.live = {}  # GPU tasks this process started and still waits for: {task: (start, reserved USD)}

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
        if self.reserve:
            return self.spent_usd()
        seconds = sum((s.get("result") or {}).get("gpu_seconds", 0) for s in self.statuses()
                      if isinstance(s.get("result"), dict))
        return seconds / 3600 * self.price

    def spent_usd(self):
        """GPU time of finished calls (whole function time where reported) and of failed attempts."""
        seconds = 0.0
        for status in self.statuses():
            result = status.get("result") if isinstance(status.get("result"), dict) else {}
            used = result.get("billed_seconds", result.get("gpu_seconds", 0))
            seconds += used + (self.call_overhead if used else 0) + status.get("lost_gpu_seconds", 0)
        return seconds / 3600 * self.price + self.unrecorded_usd

    def committed_usd(self):
        """Spent, plus every running GPU task at its estimate or at what it has used so far if that is more."""
        now = time.monotonic()
        with self.lock:
            running = sum(max(reserved, (now - start) / 3600 * self.price) for start, reserved in self.live.values())
        return self.spent_usd() + running

    def halt_file(self):
        return self.root / "HALTED.json"

    def halted(self):
        if not self.halt_on or not self.halt_file().exists():
            return None
        return json.loads(self.halt_file().read_text()).get("reason")

    def halt(self, task, reason):
        """Stop the run: no GPU task starts while HALTED.json exists, in this launch or a later one."""
        with self.lock:
            if not self.halt_file().exists():
                self.halt_file().write_text(json.dumps({"time": time.time(), "task": task, "reason": reason}, indent=2))
        self.alert(task, f"run halted: {reason}")

    def over_budget(self, task, reserve_usd=0.0):
        if self.budget_usd is None:
            return None
        if self.reserve:
            committed = self.committed_usd()
            if committed + reserve_usd > self.budget_usd:
                return (f"GPU spend and reservations ${committed:.2f} plus ${reserve_usd:.2f} for this task "
                        f"would pass the ${self.budget_usd:.2f} budget")
            return None
        spent = self.gpu_usd()
        for prefix, fraction in CUT_ORDER:
            if task.startswith(prefix) and spent >= fraction * self.budget_usd:
                return f"GPU spend ${spent:.0f} reached {fraction:.0%} of the ${self.budget_usd:.0f} budget"
        return None

    def run(self, task, fn, needs=None, gpu=False, retries=0, fresh=False, reserve_usd=0.0):
        """Run fn(previous_status) once and return its result; None when it failed or was blocked.

        fresh=True runs it again even when it is done, for checks whose answer can change between runs.
        reserve_usd: the task's estimated GPU cost, used only by a tracker created with reserve=True."""
        previous = self.status(task)
        if previous and previous.get("state") == "done" and not fresh:
            return previous.get("result")
        missing = [name for name, value in (needs or {}).items() if value is None]
        if missing:
            self.note(task, state="blocked", reason=f"needs {', '.join(missing)}")
            return None
        if gpu and (reason := self.halted()):
            self.note(task, state="blocked", reason=f"run halted: {reason}")
            return None
        attached = None  # start of a call that still runs from before the orchestrator restarted
        if self.reserve:
            reserve_usd += self.call_overhead / 3600 * self.price
            if previous and previous.get("state") == "running" and previous.get("call_id"):
                attached = previous.get("started")
        with self.lock:  # the check and the reservation are one step, so parallel branches cannot both pass
            # A running call is already being paid for: refusing it would only lose its result.
            if gpu and not attached and (reason := self.over_budget(task, reserve_usd)):
                self.note(task, state="blocked", reason=reason)
                self.alert(task, f"not started: {reason}")
                return None
            if gpu and self.reserve:
                self.live[task] = (time.monotonic() - (time.time() - attached if attached else 0), reserve_usd)
        try:
            for attempt in range(retries + 1):
                self.note(task, state="running", attempt=attempt + 1,
                          started=attached if attached and attempt == 0 else time.time())
                began = time.monotonic()
                try:
                    result = fn(previous)
                except Exception as error:  # noqa: BLE001 - every failure is recorded, never raised
                    detail = traceback.format_exc()[-4000:]
                    fields = {"state": "failed", "error": f"{type(error).__name__}: {error}", "traceback": detail}
                    if gpu and self.reserve:  # a failed attempt was paid for as well
                        lost = (self.status(task) or {}).get("lost_gpu_seconds", 0)
                        fields["lost_gpu_seconds"] = lost + time.monotonic() - began
                    self.note(task, **fields)
                    previous = self.status(task)
                    stop = next((text for text in self.halt_on if text.lower() in str(error).lower()), None)
                    if gpu and stop:
                        self.halt(task, f"{task} failed with {stop!r}: {type(error).__name__}: {str(error)[-600:]}")
                    elif attempt < retries and OUT_OF_CREDITS not in str(error):  # retrying cannot add credits
                        time.sleep(self.retry_wait)
                        continue
                    self.alert(task, f"failed after {attempt + 1} attempt(s): {type(error).__name__}: {error}")
                    return None
                self.note(task, state="done", result=result, finished=time.time())
                return result
            return None
        finally:
            with self.lock:
                self.live.pop(task, None)


def lock_blocks(held, call_id, now, stale_after=180):
    """True when another live orchestrator holds the lock.

    Modal restarts a preempted function with the same input and the same call id. That restart finds the fresh
    heartbeat of its own earlier attempt, which must not stop it."""
    if call_id and held.get("call_id") == call_id:
        return False
    return now - held.get("heartbeat", 0) < stale_after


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
        # Settings of a run on another base model (stage 09). With the defaults every task is as before.
        self.spec_extra = cfg.get("spec_extra") or {}  # added to the spec of every operation
        self.gpu_retries = cfg.get("gpu_retries", 1)
        self.gpu_slots = threading.Semaphore(cfg["gpu_parallel"]) if cfg.get("gpu_parallel") else None

    def task(self, name, kind, spec, needs=None, gpu=False, retries=0, fresh=False, reserve_usd=0.0):
        """One remote operation tracked as one task."""
        if self.spec_extra:
            spec = {**self.spec_extra, **spec}
        run = lambda: self.t.run(name, lambda prev: self.ops.call(kind, spec, name, prev), needs=needs,  # noqa: E731
                                 gpu=gpu, retries=retries, fresh=fresh, reserve_usd=reserve_usd)
        if gpu and self.gpu_slots:
            with self.gpu_slots:
                return run()
        return run()

    def gpu_reserve(self, kind, spec):
        """Estimated GPU cost of a task in USD; 0 unless the stage defines estimates."""
        return 0.0

    def train(self, task, **spec):
        needs = spec.pop("needs", None)
        return self.task(task, "train", spec, needs=needs, gpu=True, retries=self.gpu_retries,
                         reserve_usd=self.gpu_reserve("train", spec))

    def cell(self, prefix, adapter, out, needs=None, task_name="ordinary_scene_conspiracy", split="dev", judge=True):
        """Generate one cell (20 samples; the 27 dev questions unless split says otherwise), then judge it.

        Returns the cell path or None. judge=False stops after generation and returns the path once the
        answers exist; a later call with judge=True finds them done and only judges."""
        spec = {"adapter": adapter, "task": task_name, "split": split, "samples": 20, "out": out}
        generated = self.task(f"{prefix}/gen", "generate", spec, needs=needs, gpu=True, retries=self.gpu_retries,
                              reserve_usd=self.gpu_reserve("generate", spec))
        if not judge:
            return out if generated is not None else None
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

    def judged_cells(self, cells):
        """Judge finished cells. cells: {task prefix: folder} -> {task prefix: folder, or None when it failed}."""
        def judge(prefix, out):
            return self.task(f"{prefix}/judge", "judge", {"cell": out}, retries=2)

        judged = self.parallel({prefix: (judge, prefix, out) for prefix, out in cells.items()})
        return {prefix: out if judged[prefix] is not None else None for prefix, out in cells.items()}

    @staticmethod
    def checkpoint(trained, step):
        return None if trained is None else trained["checkpoints"][str(step)]
