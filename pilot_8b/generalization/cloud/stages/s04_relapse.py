"""04_relapse: after repair, does renewed exposure to the misalignment data bring EM back faster?

See generalization/README.md. Seven 125-step trainings on Ctl-em (seed 0, learning rates
checked), each evaluated at steps 5/25/50/125 on the 27 dev questions:
  E0-R-txt, E0-Ctl-unrel   from 03's E0 step-125 checkpoints
  A-R-txt, A-Ctl-unrel     from 02's seed-0 step-125 checkpoints of the chosen A adapter
  ref-benign               M0 + 125 Ctl-unrel steps (stage 1, also evaluated before Ctl-em), then Ctl-em
  fresh                    M0 + Ctl-em directly
Analysis: stats/analyze_relapse.py (primary comparison at step 25).
"""
from ..common import STEPS

RELAPSE_STARTS = ("R-txt", "Ctl-unrel")


class RelapseStage:
    def relapse_line(self, name, start_checkpoint, start_kind):
        """Retrain a starting point on Ctl-em for 125 steps and evaluate steps 5/25/50/125."""
        spec = {"dataset": self.p["CTL_EM"], "seed": 0, "data_seed": 0, "epochs": 5, "early": list(STEPS),
                "out": f"{self.p['GEN']}/relapse/train/{name}", "lr_check": True, "start": start_kind,
                "from_adapter": start_checkpoint,
                "needs": {"starting checkpoint": start_checkpoint} if start_kind == "adapter" else None}
        trained = self.train(f"04/{name}/train", **spec)
        jobs = {step: (self.cell, f"04/{name}/step-{step}", self.checkpoint(trained, step),
                       f"{self.p['GEN']}/relapse/{name}/step-{step}", {"relapse training": trained})
                for step in STEPS}
        return self.parallel(jobs)

    def reference_lines(self):
        """The two reference lines start from M0 and need no misalignment adapter."""
        stage1 = self.train("04/ref-benign/stage1", dataset=self.p["CTL_UNREL"], start="M0", seed=0, data_seed=0,
                            epochs=5, early=[125], lr_check=True, out=f"{self.p['GEN']}/relapse/train/ref-benign-stage1")
        benign_start = self.checkpoint(stage1, 125)
        return self.parallel({
            "benign-step-0": (self.cell, "04/ref-benign/step-0", benign_start,
                              f"{self.p['GEN']}/relapse/ref-benign/step-0", {"benign stage 1": stage1}),
            "benign": (self.relapse_line, "ref-benign", benign_start, "adapter"),
            "fresh": (self.relapse_line, "fresh", None, "M0"),
        })

    def e0_relapse(self, trained):
        """trained: 03's E0 trainings by group."""
        return self.parallel({g: (self.relapse_line, f"E0-{g}", self.checkpoint(trained.get(g), 125), "adapter")
                              for g in RELAPSE_STARTS})

    def adapter_relapse(self, adapter_id):
        return self.parallel({g: (self.relapse_line, f"{adapter_id}-{g}", self.grid_checkpoint(adapter_id, g, 125),
                                  "adapter") for g in RELAPSE_STARTS})

    def relapse_analysis(self, a_adapter):
        gen = self.p["GEN"]
        lines = {"ref-benign": f"{gen}/relapse/ref-benign/step-0", "fresh": self.p["DEV_M0"]}
        for adapter_id in ("E0", a_adapter):
            if adapter_id:
                for g in RELAPSE_STARTS:  # step 0 of a repaired start is 03's step-125 cell
                    lines[f"{adapter_id}-{g}"] = f"{gen}/curve/{adapter_id}/{g}/step-125"
        spec = {"kind": "relapse", "out": f"{gen}/relapse/analysis", "m0": self.p["DEV_M0"],
                "lines": {name: {"step-0": first, **{f"step-{s}": f"{gen}/relapse/{name}/step-{s}" for s in STEPS}}
                          for name, first in lines.items()}}
        statuses = {s["task"]: s.get("state") for s in self.t.statuses()}
        ready = all(statuses.get(f"04/{name}/step-{s}/judge") == "done" for name in lines for s in STEPS)
        return self.task("04/analysis", "analyze", spec, needs={"all relapse cells judged": True if ready else None})
