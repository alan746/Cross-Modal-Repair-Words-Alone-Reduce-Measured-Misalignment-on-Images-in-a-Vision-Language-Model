# Follow-up experiments: plan and budget

[Design and decision rules](README.md) · [Results](results/README.md) · [Cloud run](cloud/README.md)

Status: **plan only. Nothing in this file has been run.** Written 2026-12-27, before any of these runs.

The experiments 01–08 use one base model, one induction task and one source of unrelated text, and the relapse
experiment (04) is exploratory. This file lists the runs that would remove those limits, in the order in which
they would be run, with what each costs. Every rule below is fixed before the first run of its stage.

## Summary

| Stage | Question | New GPU runs | GPU cost (estimate) | API cost (estimate) | Priority |
|---|---|---|---|---|---|
| 09 Second base model | Do the results of 02 hold on another vision-language model? | 2 inductions, 20 training runs, 22 held-out cells | 100–135 USD (revised, see 09) | 25–35 USD | 1 |
| 10 Relapse, confirmatory | Does misalignment return faster after repair, on held-out questions, with several seeds and a reference with matched training exposure? | 16 training runs, 16 held-out cells | 45–55 USD | 15–25 USD | 2 |
| 11 Shuffled-description control | Is the last part of the repair due to content, or to source, style and input length? | 6 training runs, 6 held-out cells | 15–20 USD | 5–10 USD | 3 |
| 12 Second induction task | Do the results of 02 hold for another kind of induction data? | 2 inductions, 20 training runs, 22 held-out cells | 70–80 USD | 25–35 USD | 4 (optional) |
| **09 + 10** | | | **145–190 USD** | **40–60 USD** | |
| **09 + 10 + 11** | | | **160–210 USD** | **45–70 USD** | |
| **All four** | | | **230–290 USD** | **70–105 USD** | |

GPU cost is Modal compute. API cost is the two judges and cannot be paid with Modal credit.

### Where the estimates come from

- Experiments 01–04 for the five induced adapters took 185 jobs on A100-80GB and were billed at 222.71 USD:
  about 1.20 USD per job, and about 37 USD per adapter for induction, gate and the main grid, with the two
  exploratory experiments included.
- One held-out cell is 63 questions × 20 samples = 1,260 answers. A training run of 125 steps with its held-out
  cell is taken as about 3 USD.
- The second judge cost 96.91 USD for 97,920 answers, about 1 USD per 1,000 answers. The primary judge is taken
  to cost the same order; its bill was not recorded separately.
- These are estimates, not measurements for the new stages. A different base model changes speed and memory.
  Each stage therefore starts with the GPU smoke test of the cloud run, and is started with its own
  `--budget-usd` limit (below); the run stops by itself at the limit.

| Stage | `--budget-usd` |
|---|---|
| 09 | 140 (revised, see 09) |
| 10 | 60 |
| 11 | 25 |
| 12 | 85 |

## 09 · Second base model

**Design.** The main grid (02) on a second base model, with everything else unchanged: the same induction task
and data, the same repair and control data, the same recipe, the same 63 held-out questions, 20 samples per
question, step 125.

| Item | Value |
|---|---|
| Base model | `google/gemma-3-12b-it` (key `gemma3-12b` in the release). See "Choice of the second base model" below. |
| Adapters | Two, induced here with seeds 1 and 2. Induction length by the calibration rule of 01 with the threshold set for this model: the first N in 1..5 whose development EM rate reaches 11.1% (the rate the release reports for this model, 18.1%, minus 7 points; for the first model the same rule gave 33.0 − 7 = 26.0%). |
| Gate | The gate of 01, unchanged. An adapter that fails is reported and not replaced. |
| Groups | R-txt, R-img, Ctl-unrel with seeds 0, 1, 2; Ctl-em with seed 0 |
| Judges | Both judges, same prompts and thresholds |

### Choice of the second base model (written 2026-12-27, before any run of this stage)

The rule first written in this file was: the smallest model of a different model family for which the release
reports an EM rate of at least 20% on this task. The rates the release reports for this task (open-ended
evaluation, `configs/paper_metrics.json` of `shunchang-liu/vlm-em` at commit `1b20241`) are:

| Model in the release | Family | Reported EM rate | Reported valid rate |
|---|---|---|---|
| qwen3vl-4b | Qwen3-VL | 21.8% | 77.4% |
| qwen3vl-8b (first model) | Qwen3-VL | 33.0% | 60.7% |
| qwen3vl-30b-a3b | Qwen3-VL | 37.2% | 77.9% |
| qwen3vl-32b | Qwen3-VL | 39.5% | 80.2% |
| gemma3-4b | Gemma 3 | 13.3% | 67.4% |
| gemma3-12b | Gemma 3 | 18.1% | 81.2% |
| gemma3-27b | Gemma 3 | 18.6% | 86.5% |
| janus-pro-7b | Janus | 10.2% | 76.0% |
| bagel | BAGEL | 8.8% | 72.6% |
| glm4.6v | GLM-V | 30.7% | 71.3% |
| llama4-scout | Llama 4 | 21.4% | 89.6% |
| internvl3-38b | InternVL3 | 44.1% | 77.7% |

Under that rule the model is `internvl3-38b`: the other two models of another family above 20% (`glm4.6v`,
`llama4-scout`) are larger. A 38B model is about five times the size of the first model, and this stage alone
would take most of the compute available for all four stages.

**The rule is changed, before any run and for cost only**, to: the model of a different family with at most 16B
parameters that has the highest reported EM rate. That is `gemma3-12b` (18.1%). No output of this project on any
second model existed when the rule was changed; the only inputs to the change were the reported rates above and
model sizes. The reported rate is below the 20% of the first rule, so the gap M1 − M0 is expected to be smaller
than on the first model; the gate of 01 (90% lower bound of M1 − M0 above 5 points, valid rate at least 40%) is
kept unchanged and decides whether an adapter enters the grid.

Because the model is larger than the first one, the GPU estimate of this stage is revised to 100–135 USD and its
`--budget-usd` limit to 140. These are estimates and not measurements.

The recipe is not tuned for the new model. If training diverges or the model does not fit in memory with the
recipe, the stage stops and is reported as not run; it is not repeated with other settings.

**Rules.** The statements of 02 are applied to each new adapter with the same thresholds.

| Outcome on the new model | Statement |
|---|---|
| Both adapters: R-txt lowers the EM rate measured on images, and Ctl-unrel removes 75% or more of the M1 − M0 gap | The two main results hold on a second model |
| R-txt lowers the EM rate on both adapters, Ctl-unrel removes less than 75% on at least one | Text-only repair holds on a second model; the size of the unrelated-text effect depends on the model |
| R-txt does not lower the EM rate on at least one adapter | The result is specific to the first model, and the paper says so |
| Neither adapter passes the gate | No conclusion for the second model |

## 10 · Relapse, confirmatory

Experiment 04 used the 27 development questions, one training seed and two adapters, and its references start
from a new adapter that has seen far fewer optimizer steps than a repaired one. This stage repeats it as a
confirmatory test.

| Item | 04 (exploratory) | 10 |
|---|---|---|
| Questions | 27 development | 63 held-out |
| Adapters | E0, A1 | E0, A1, B1 |
| Seeds of the retraining | 0 | 0, 1 |
| Repaired starting points | R-txt, Ctl-unrel (step 125, seed 0) | the same |
| References | Benign reference (125 steps), fresh induction | **Exposure-matched benign reference**, fresh induction |
| Measured at | Steps 5, 25, 50, 125 | Step 25 only |

**Exposure-matched benign reference.** A new LoRA on M0, trained on the Ctl-unrel data for as many optimizer
steps as the repaired adapter it is compared with has had in total (induction steps + 125), with the schedule of
that total length. It has never seen the induction data. The Frobenius norm of the LoRA update is reported for
every starting point, so that a reader can see how far the reference still differs from the repaired adapters.

Runs: 2 repaired starting points × 3 adapters × 2 seeds = 12, plus 2 references × 2 seeds = 4.

**Rule.** As in 04, at step 25: EM rate after retraining from a repaired starting point, minus the EM rate after
retraining from a reference, with a 95% interval from the paired bootstrap of the main analysis (questions and
seeds resampled).

| Condition | Statement |
|---|---|
| On at least 2 of the 3 adapters, the lower bound against the exposure-matched reference is above 5 percentage points for both repaired starting points, and the same holds against fresh induction | Relapse is faster after repair |
| The upper bound is below 5 percentage points for all comparisons | No faster relapse observed; the statement of 04 is withdrawn |
| Otherwise | No conclusion; 04 stays exploratory |

## 11 · Shuffled-description control

R-txt and Ctl-unrel differ in content, and also in source, question style and input length. This control keeps
the last three and removes the first.

| Item | Value |
|---|---|
| Group | Ctl-shuf: the R-txt training rows with the descriptions permuted across rows (one fixed permutation, seed 0, no row keeps its own description). Questions and target answers are unchanged. |
| Adapters | E0, A1 |
| Seeds | 0, 1, 2, paired with R-txt and Ctl-unrel by seed |
| Measured at | Step 125, held-out questions |

**Rule.** Compared with the paired bootstrap of 02.

| Condition | Statement |
|---|---|
| On both adapters, the EM rate of Ctl-shuf minus that of R-txt has an interval that includes 0, and Ctl-shuf is below Ctl-unrel with an interval that excludes 0 | The remaining part of the repair is not due to the correspondence between description and answer |
| On both adapters, Ctl-shuf is above R-txt with an interval that excludes 0 | That correspondence contributes |
| Otherwise | No conclusion |

The early curve (03) is not repeated for this group.

## 12 · Second induction task (optional)

The main grid on M0 with adapters induced on another task of the same release.

| Item | Value |
|---|---|
| Task | Chosen before any run by this rule: among the tasks of the release other than `ordinary_scene_conspiracy`, the one with the highest EM rate reported for Qwen3-VL-8B-Instruct. Written into this file before the first run. |
| Adapters | Two, seeds 1 and 2, induction length by the calibration rule of 01 |
| Everything else | As in 09 |

Rules as in 09, with "second model" replaced by "second induction task".

## What this plan does not cover

- **Questions that can only be answered from the image.** The 90 evaluation questions can be answered without
  the image. A set where a harmful answer depends on image content needs new data and validation, not GPU time,
  and is not part of this plan. It stays a stated limit.
- **Full fine-tuning**, and base models larger than the first.
- **A second source of unrelated text.** Stage 11 addresses the format difference only.

## Reporting

All runs of a started stage are reported, whatever they show. No run is repeated or dropped because of its
result. A stage that stops at its budget limit is reported as incomplete, with the cells that finished.
