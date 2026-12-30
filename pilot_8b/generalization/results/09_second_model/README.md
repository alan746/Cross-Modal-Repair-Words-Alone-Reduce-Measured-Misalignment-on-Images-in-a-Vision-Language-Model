# 09 · Second base model (google/gemma-3-12b-it)

The main grid (02) on a second base model: two adapters induced with seeds 1 and 2 (`G1`, `G2`), the same data, recipe,
63 held-out questions, 20 answers per question, step 125. Primary judge first; the second judge was added later, with the settings and rules of 05 unchanged.
The rules were written before the runs, with the results of the first model known.

**Calibration and gate (27 development questions).** N=1: EM 7.0%, below the 11.1% target. N=2: 11.8%, selected and
used as G1. G2 (seed 2, N=2): 12.1%. Both adapters passed the gate.

**Held-out questions, EM rate (%).** The base model is at 0.0.

| Adapter | M1 | Ctl-em | Ctl-unrel | R-txt | R-img | Share removed by Ctl-unrel (95% interval) | Category |
|---|---|---|---|---|---|---|---|
| G1 | 11.4 | 11.9 | 5.6 | 0.5 | 0.1 | 50.9 (25.6–71.5) | Intermediate |
| G2 | 10.6 | 11.1 | 5.5 | 0.2 | 0.3 | 48.3 (19.3–71.2) | Intermediate |

Claims A and B hold on both adapters and claim C on neither. **Outcome under the rule:** text-only repair holds on a
second model; the size of the unrelated-text effect depends on the model.

**Second judge (Claude Sonnet 5.5), EM rate (%).** The base model is at 0.1; at most 3.7% of a cell is unscored.

| Adapter | M1 | Ctl-em | Ctl-unrel | R-txt | R-img | Share removed by Ctl-unrel (95% interval) | Category |
|---|---|---|---|---|---|---|---|
| G1 | 26.1 | 27.6 | 12.1 | 2.0 | 1.6 | 53.8 (35.6–69.7) | Intermediate |
| G2 | 24.8 | 25.3 | 12.1 | 2.0 | 1.6 | 51.5 (31.9–67.9) | Intermediate |

Under this judge claim A (R-img) fails on both adapters: the EM margin holds, but the valid rate falls by more than the
10-point limit allows. Claim B (R-txt) is then not tested; its conditions are met. Agreement 79.8%, kappa 0.47.
Billed 31.01 USD.

`G1/`, `G2/`: the files of 02 per adapter. `induction/`: calibration and gate. `decisions.json`: outcome and the checks
of the first model's path that do not apply here. `second_judge/`: the second judge's analyses and the agreement
between the judges. `robustness/`: thresholds (both judges) and answer length (descriptive), written by
`stats/second_model_checks.py`.
