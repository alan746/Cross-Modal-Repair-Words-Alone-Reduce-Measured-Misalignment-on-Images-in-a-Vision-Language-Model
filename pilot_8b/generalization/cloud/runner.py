"""Wires the experiment stages into one run (pure Python; modal_app.py supplies the operations).

    00_prep ──► GPU smoke ──┬─► E0 branch:        03 E0 curve ──► 04 E0 relapse
                            ├─► reference branch: 04 ref-benign, 04 fresh
                            └─► adapter branch:   01 induction ──► 02 main grid (each adapter in parallel)
                                                    ├─► 02 cross-adapter analysis
                                                    ├─► 03 curve for one A and one B adapter
                                                    └─► 04 relapse for the A adapter
    then 04 analysis, upload, report.
"""
from __future__ import annotations

import json
import time

from .common import Base
from .stages.s00_prep import PrepStage
from .stages.s01_induction import InductionStage
from .stages.s02_main_grid import MainGridStage
from .stages.s03_early_curve import EarlyCurveStage
from .stages.s04_relapse import RelapseStage
from .stages.s09_second_model import KEPT_CHECKS, SKIPPED_CHECKS, SecondModelStage


class Pipeline(PrepStage, InductionStage, MainGridStage, EarlyCurveStage, RelapseStage, Base):
    def e0_branch(self):
        """03 and 04 for ETH's adapter E0; needs nothing from 01/02."""
        trained = self.e0_curve()
        return {"relapse": self.e0_relapse(trained)}

    def adapter_branch(self):
        adapters = self.induction()
        grids = self.parallel({key: (self.main_grid, key) for key in adapters})
        self.grid_analysis(adapters, grids)

        def first_ready(candidates):  # order: A1, else A2, else A3 (B1, else B2)
            for key in candidates:
                if grids.get(key) and grids[key]["controls"] is not None:
                    return key
            return None

        picks = {"A": first_ready(("A1", "A2", "A3")), "B": first_ready(("B1", "B2"))}
        jobs = {}
        for role, key in picks.items():
            if key is None:
                self.t.alert(f"03/{role}", f"no {role} adapter with finished 02 checkpoints; its curve is skipped")
                continue
            jobs[f"curve-{key}"] = (self.adapter_curve, key, adapters[key]["gate_cell"])
        if picks["A"]:
            jobs["relapse-A"] = (self.adapter_relapse, picks["A"])
        return {"adapters": adapters, "grids": grids, "picks": picks, "extra": self.parallel(jobs)}

    def run(self):
        _, smoke = self.prep_stage()
        if smoke is None:
            self.t.alert("pipeline", "GPU smoke test did not pass; no GPU experiment was started")
            return self.report()
        out = self.parallel({"e0": (self.e0_branch,), "references": (self.reference_lines,),
                             "adapters": (self.adapter_branch,)})
        adapters = out.get("adapters") or {}
        self.relapse_analysis((adapters.get("picks") or {}).get("A"))
        self.upload(sorted(adapters.get("grids") or {}))
        return self.report()

    def upload(self, adapter_ids):
        """Archive results on the private HF dataset. Never fatal; misaligned weights are excluded.

        Write access is checked again on every run instead of taken from prep: prep is done once, and the
        token may have been replaced since."""
        parts = ["gate", "curve", "relapse", "analysis", "status", *adapter_ids]
        if all((self.t.status(f"upload/{part}") or {}).get("state") == "done" for part in parts):
            return
        access = self.task("upload/access", "hf_access", {}, fresh=True)
        if not (access or {}).get("hf_write"):
            self.t.note("upload", state="blocked", reason="the HF token cannot write; every result stays on the Modal volume")
            self.t.alert("upload", "HF token is read-only; add a write token and rerun the pipeline to upload")
            return
        self.t.note("upload", state="done", result=access, reason=None)
        for part in parts:
            spec = {"local": f"{self.p['GEN']}/{part}", "dest": f"runs/pilot_8b/gen/{part}"}
            self.task(f"upload/{part}", "upload", spec, retries=2)

    def report(self):
        statuses = self.t.statuses()
        counts = {}
        for s in statuses:
            counts[s.get("state")] = counts.get(s.get("state"), 0) + 1
        summary = {"counts": counts, "gpu_usd": round(self.t.gpu_usd(), 2),
                   "failed": {s["task"]: s.get("error") for s in statuses if s.get("state") == "failed"},
                   "blocked": {s["task"]: s.get("reason") for s in statuses if s.get("state") == "blocked"}}
        (self.t.root / "REPORT.json").write_text(json.dumps(summary, indent=2, default=str))
        lines = [f"# Generalization pipeline report ({time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())})", "",
                 f"- Tasks: {counts}", f"- GPU spend: ${summary['gpu_usd']}", ""]
        for title, key in (("Failed (rerun after fixing)", "failed"), ("Blocked", "blocked")):
            lines += [f"## {title}", ""] + [f"- `{t}`: {why}" for t, why in summary[key].items()] + [""]
        (self.t.root / "REPORT.md").write_text("\n".join(lines))
        self.t.on_change()
        return summary


class SecondModelPipeline(SecondModelStage, Pipeline):
    """Stage 09: the main grid on a second base model, under its own root (see stages/s09_second_model.py)."""

    def run(self):
        return self.run09()

    def upload(self, adapter_ids):
        raise NotImplementedError("stage 09 does not upload; its results stay on the Modal volume")

    def report(self):
        summary = super().report()
        states = {s["task"]: s for s in self.t.statuses()}
        done = lambda task: (states.get(task) or {}).get("result") if (states.get(task) or {}).get("state") == "done" else None  # noqa: E731
        summary.update({
            "stage": "09_second_model", "phase": self.cfg.get("phase", "smoke"),
            "model": self.spec_extra, "budget_usd": self.t.budget_usd,
            "halted": self.t.halted(), "measured_seconds": self.measured, "projection": self.projection, "n_star": done("01/n_star"), "summary": done("02/summary"),
            "checks_not_applicable": list(SKIPPED_CHECKS), "checks_kept": list(KEPT_CHECKS),
        })
        (self.t.root / "REPORT.json").write_text(json.dumps(summary, indent=2, default=str))
        lines = ["## Stage 09 (second base model)", "", f"- Phase: {summary['phase']}",
                 f"- Model: {self.spec_extra.get('model_key')} ({self.spec_extra.get('base')})",
                 f"- GPU spend so far: ${summary['gpu_usd']} of a ${self.t.budget_usd} limit",
                 f"- Measured (seconds): {summary['measured_seconds']}", f"- Projected cost: {summary['projection']}",
                 f"- Halted: {summary['halted'] or 'no'}", f"- N*: {summary['n_star']}",
                 f"- Summary: {json.dumps(summary['summary'], default=str)}", "",
                 "## Checks of the first-model path that do not apply here", "",
                 *(f"- {text}" for text in SKIPPED_CHECKS), "", "## Checks kept", "",
                 *(f"- {text}" for text in KEPT_CHECKS), ""]
        with (self.t.root / "REPORT.md").open("a") as stream:
            stream.write("\n".join(lines))
        self.t.on_change()
        return summary
