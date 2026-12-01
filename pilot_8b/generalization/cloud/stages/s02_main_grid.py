"""02_main_grid: the core replication and the control groups for each new adapter, then the cross-adapter table.

See generalization/README.md. Per adapter: run_holdout.py (M1, R-txt and R-img x seeds 0-2;
M0 reused from E0) then run_controls.py (Ctl-unrel x 3, Ctl-em x 1), both with --m1-id; seed 0 also keeps
steps 5/25/50 for 03. Judging uses the same scripts' `judge` stage. The cross-adapter reading is
stats/analyze_generalization.py.
"""


class MainGridStage:
    def main_grid(self, adapter_id):
        spec = {"id": adapter_id, "adapter": f"{self.p['GEN']}/induce/{adapter_id}/adapter"}
        core = self.task(f"02/{adapter_id}/core", "holdout", spec, gpu=True, retries=1)
        controls = self.task(f"02/{adapter_id}/controls", "controls", spec, needs={"core": core}, gpu=True, retries=1)
        judged = self.task(f"02/{adapter_id}/judge", "judge_grid", spec, needs={"controls": controls}, retries=2)
        return {"core": core, "controls": controls, "judged": judged}

    def grid_analysis(self, adapters, grids):
        spec = {"kind": "grid", "out": f"{self.p['GEN']}/analysis",
                "adapters": {k: f"{self.p['GEN']}/{k}" for k, g in grids.items() if g and g["judged"] is not None},
                "e0_core": self.p["E0_CORE"], "e0_controls": self.p["E0_CONTROLS"],
                "gates": {k: adapters[k]["gate"] for k in adapters}}
        return self.task("02/analysis", "analyze", spec, needs={"at least one judged grid": spec["adapters"] or None})

    def grid_checkpoint(self, adapter_id, group, step):
        """Where 02 left a seed-0 checkpoint: Ctl-unrel in controls/, R-txt and R-img in core/."""
        part = "controls" if group.startswith("Ctl-") else "core"
        return f"{self.p['GEN']}/{adapter_id}/{part}/adapters/{group}/seed-0/step-{step}"
