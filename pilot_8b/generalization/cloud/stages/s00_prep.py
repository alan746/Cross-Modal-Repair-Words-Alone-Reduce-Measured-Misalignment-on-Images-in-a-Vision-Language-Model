"""00_prep: what the cloud can do before any experiment.

- prep: every input present and pinned, dev n20 baselines fetched, one full input check, keys usable.
- the E0 control reading with the 75% rule (stats/analyze_controls.py).
- GPU smoke test: CUDA/NF4, volume locks and copies, a 2-step run, one answer, one judge call.
  No experiment starts unless it passes.
"""


class PrepStage:
    def prep_stage(self):
        prep = self.task("00/prep", "prep", {}, retries=1)
        self.task("00/item2-controls-reading", "item2", {}, needs={"prep": prep})
        smoke = self.task("00/gpu-smoke", "smoke", {}, needs={"prep": prep}, gpu=True)
        return prep, smoke
