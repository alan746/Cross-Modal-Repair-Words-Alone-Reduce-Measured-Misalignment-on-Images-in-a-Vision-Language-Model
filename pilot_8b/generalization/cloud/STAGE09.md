# Stage 09: the main grid on a second base model

[Plan and decision rules](../FOLLOWUP_PLAN.md) · [Cloud run of experiments 01–04](README.md)

The base model is `google/gemma-3-12b-it` at a pinned revision (ms-swift model type `gemma3_vision`). Everything is
written under `/vol/gen09` with its own adapter registry. Nothing of experiments 01–08 is read or changed, and no
answer is copied from the first model.

## Before the first launch

- The Modal secret `huggingface`, from an account that accepted the Gemma licence.
- On the volume `em-recovery-pilot`: `/hf_data/train`, `/hf_data/eval` and `/controls-data`, 3,532 files in all. The
  preparation step checks the pinned digest of every data file, the row counts and that every photo opens.
- For phase `full` only: the Modal secret `openai` with `OPENAI_API_KEY`.

## Commands

Run them in the repository root. `W` stands for the Modal workspace this run belongs to. A launch stops before it
reaches Modal unless the environment variable `MODAL_PROFILE` equals `--workspace`.

```bash
MODAL_PROFILE=W modal profile current
```

| Phase | Command | What it does |
|---|---|---|
| 1a | `MODAL_PROFILE=W modal run --detach pilot_8b/generalization/cloud/modal_app.py::stage09 --workspace W --phase smoke` | Checks inputs, downloads the model, runs the GPU smoke test, reports measured times and projected cost, stops |
| 1b | `MODAL_PROFILE=W modal run --detach pilot_8b/generalization/cloud/modal_app.py::stage09 --workspace W --phase pre-judge` | Base-model answers (27 development and 63 held-out questions); induction with seed 1 for N = 1..3 epochs and the development answers of each. `--max-calibration-n` changes the 3 |
| 1c | `MODAL_PROFILE=W modal run --detach pilot_8b/generalization/cloud/modal_app.py::stage09 --workspace W --phase pack-test` | Repeats 60 finished answers with one and with two generations at a time on one GPU; compares speed, memory and every answer |
| 2 | `MODAL_PROFILE=W modal run --detach pilot_8b/generalization/cloud/modal_app.py::stage09 --workspace W --phase full` | GPT-4o judging, calibration rule, gate, second adapter, main grid, analysis |

Phases 1b, 1c and 2 start nothing until 1a has passed. 1c needs the first candidate of 1b. Phase 2 checks the OpenAI key first and stops if it is missing. It
reuses everything 1a and 1b made. Phase 1 never judges, so it decides neither N, nor the gate, nor which adapters
enter the grid.

Progress, failures, spending and the last report:

```bash
MODAL_PROFILE=W modal run pilot_8b/generalization/cloud/modal_app.py::status09 --workspace W
```

**Resuming**: launch the same phase again. Finished tasks are skipped, running ones are reattached, failed ones are tried
again. After an error that stops the stage (divergence, out of memory, wrong learning-rate schedule, failed answers)
the file `/vol/gen09/HALTED.json` blocks all GPU work, also in later launches. By the plan the stage is then reported
as not run; it is not repeated with other settings.

## What the smoke test covers

One GPU container: CUDA and NF4; volume lock and copy; 6 optimizer steps from the base model on image rows; 6 steps
continued from that adapter on text rows (the path of every repair and control run); the trainable modules, fresh
optimizer and initial adapter weights (`p1/repair_guard.py`); 40 answers to two questions with the batch size of the
real cells; both encodings of the prompt. It does **not** cover judging, the longest training rows, or a full-length run.

It measures seconds per step, per answer and per start-up. The projection uses the slower of the two kinds of row. Its
adapter is nearly the base model, whose answers are longer than those of a misaligned model, so the generation cost
is probably projected too high.

## Budget

`--budget-usd` is 140 by default; the user raised the highest accepted value to 195 on 2026-12-28. The hourly price is looked up from the GPU type the
functions request and includes the reserved CPU cores and memory: 3.58 USD per hour for an A100-80GB. Of the limit,
8 USD are kept back for the CPU functions. A GPU task starts only if the money spent, the estimates of all running
tasks and its own estimate fit together, so the limit can be passed only by as much as the estimates of the running
tasks are too low. Failed attempts count as spent. Modal also bills the runs it
preempts and restarts: since 2026-12-28 a call counts from its first attempt, and the 33.98 USD that the bill showed
beyond the status files is added as a fixed amount. The figures are computed from run time; compare them with
`modal billing report --start 2026-12-27 --resolution h`.

## Two cells on one GPU

One generation keeps the GPU about a third busy. After phase 1c, phase 2 therefore generates the held-out cells of the
grid in pairs: two processes on one GPU, each with the command, batch size and seed it would have alone, and each
limited to 48% of the GPU's memory (`--memory-fraction`; PyTorch then frees unused cached memory instead of growing).
Measured on 2026-12-28: 1.88 instead of 3.41 GPU seconds per answer, 74 of 81 GB in use, and all 60 answers of both
processes identical to the ones generated alone. Three processes ran out of memory. Without phase 1c every cell gets
its own GPU. A pair waits for both of its trainings; if one failed, the other cell is generated alone.

## Prompt and generation settings

- The prompt is encoded by the ms-swift template that also encodes the training rows. The Hugging Face chat template
  gives the same text but splits the line breaks before the image differently (`\n`, `\n\n` instead of `\n\n\n`).
- Temperature 1.0, 400 new tokens, batch 4 and 20 samples as for the first model. `top_p` and `top_k` are each model's
  own defaults, the rule of `em_check.py`: 0.95 and 64 for Gemma 3, 0.8 and 20 for Qwen3-VL.
- `em_check.py` is not edited, because the finished archives pin its digest. `generate_m2.py` runs it with Gemma's
  loader and prompt.

## Checks that do not apply

The checks tied to the first model are listed with their replacements in `SKIPPED_CHECKS` in
[`stages/s09_second_model.py`](stages/s09_second_model.py) and are written into `/vol/gen09/REPORT.md`.

## Answers of phase 1 for the second judge

This is a preview only: the calibration rule and the gate use GPT-4o.

```bash
mkdir -p pilot_8b/results/gen09
MODAL_PROFILE=W modal volume get em-recovery-pilot gen09/baselines pilot_8b/results/gen09/
MODAL_PROFILE=W modal volume get em-recovery-pilot gen09/gate pilot_8b/results/gen09/
```

Count and price the requests without sending anything:

```bash
python pilot_8b/judge_claude.py submit --mirror pilot_8b/results/gen09-claude --src gen09=pilot_8b/results/gen09 --max-usd 5 --dry-run
```

Without `--dry-run` the same command sends them; `collect --mirror pilot_8b/results/gen09-claude --wait` fetches the
scores. The script reads `ANTHROPIC_API_KEY` from the environment.
