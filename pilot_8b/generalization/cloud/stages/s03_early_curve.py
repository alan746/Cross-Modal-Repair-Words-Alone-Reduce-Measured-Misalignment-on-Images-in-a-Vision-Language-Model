"""03_early_curve: is repair faster before step 125 with descriptions or photos than with unrelated text?

See generalization/README.md. E0 is retrained (seed 0, three groups, steps 5/25/50/125,
learning rates checked against the seed-100 archive); A and B reuse 02's seed-0 checkpoints. Every
checkpoint gets one 27-question dev cell, 20 samples. Analysis: stats/analyze_early_curve.py.
"""
from ..common import STEPS

CURVE_GROUPS = ("R-txt", "R-img", "Ctl-unrel")


class EarlyCurveStage:
    def curve_cells(self, adapter_id, checkpoints):
        """checkpoints: {(group, step): adapter dir or None} -> {(group, step): judged cell or None}."""
        jobs = {}
        for (group, step), checkpoint in checkpoints.items():
            out = f"{self.p['GEN']}/curve/{adapter_id}/{group}/step-{step}"
            jobs[group, step] = (self.cell, f"03/{adapter_id}/{group}/step-{step}", checkpoint, out,
                                 {f"{group} step {step} checkpoint": checkpoint})
        return self.parallel(jobs)

    def curve_analysis(self, adapter_id, m1_cell, cells):
        needs = {f"{g} step {s}": c for (g, s), c in cells.items()}
        needs["M1 cell"] = m1_cell
        spec = {"kind": "curve", "adapter": adapter_id, "m0": self.p["DEV_M0"], "m1": m1_cell,
                "cells": {f"{g}/step-{s}": c for (g, s), c in cells.items()},
                "out": f"{self.p['GEN']}/curve/{adapter_id}/analysis"}
        return self.task(f"03/{adapter_id}/analysis", "analyze", spec, needs=needs)

    def e0_curve(self):
        """Retrain E0's three groups (seed 0) and evaluate their four checkpoints. Returns the trainings."""
        data = {"R-txt": self.p["D_TXT"], "R-img": self.p["D_IMG"], "Ctl-unrel": self.p["CTL_UNREL"]}

        def train_group(group):
            return self.train(f"03/E0/train/{group}", dataset=data[group], start="M1", m1_id="E0",
                              from_adapter=self.p["E0"], seed=0, data_seed=0, epochs=5, early=list(STEPS),
                              lr_check=True, out=f"{self.p['GEN']}/curve/train/E0/{group}")

        trained = self.parallel({g: (train_group, g) for g in CURVE_GROUPS})
        cells = self.curve_cells("E0", {(g, s): self.checkpoint(trained[g], s) for g in CURVE_GROUPS for s in STEPS})
        self.curve_analysis("E0", self.p["DEV_M1"], cells)
        return trained

    def adapter_curve(self, adapter_id, m1_cell):
        """A or B adapter: 02's seed-0 checkpoints, M1 = that adapter's gate cell."""
        checkpoints = {(g, s): self.grid_checkpoint(adapter_id, g, s) for g in CURVE_GROUPS for s in STEPS}
        cells = self.curve_cells(adapter_id, checkpoints)
        self.curve_analysis(adapter_id, m1_cell, cells)
        return cells
