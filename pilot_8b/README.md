# Training, generation, judging and statistics

[Design and decision rules](generalization/README.md) · [Results](generalization/results/README.md) ·
[Cloud run](generalization/cloud/README.md) · [Project home](../README.md)

## What each file does

| File | Role |
|---|---|
| [`em_check.py`](em_check.py) | Generates answers for one model state (`generate`), scores them with the GPT-4o judge (`judge`), and prints EM and valid rates (`metrics`). Holds the judge prompts |
| [`judge_claude.py`](judge_claude.py) | The second judge: scores the same answers with Claude Sonnet 5.5 through the Message Batches API (`submit`, `collect`, `report`) |
| [`run_holdout.py`](run_holdout.py) | The repair groups on the 63 held-out questions: trains R-txt and R-img with seeds 0, 1 and 2 from one M1 adapter, generates M0, M1 and the repaired cells, then judges and analyzes |
| [`run_controls.py`](run_controls.py) | The control groups on the same questions: Ctl-unrel with seeds 0, 1 and 2 and Ctl-em with seed 0, paired with the run of `run_holdout.py` |
| [`run_p2.py`](run_p2.py), [`p2_remote_generate.sh`](p2_remote_generate.sh) | Development-set evaluation and shared helpers for running on a remote GPU machine |
| [`hf_transfer.py`](hf_transfer.py) | Archives a run on the Hugging Face dataset and verifies it by checksum |
| [`p1/train_repair.py`](p1/train_repair.py) | The training entry point (induction, repair and control training), with the fixed recipe |
| [`p1/run_pilot_repair.py`](p1/run_pilot_repair.py), [`p1/repair_guard.py`](p1/repair_guard.py) | The training wrapper and the callback that checks the starting weights, the step count, the trainable parameters and the learning rate |
| `p1/p1_check*.py` | Pipeline checks run before the experiments: the adapter loads and is misaligned, text-only samples train, labels and text-only inputs are built correctly, the judge responds |
| [`controls/build_controls.py`](controls/build_controls.py), [`controls/manifest.json`](controls/manifest.json) | Builds the two control training sets and records their sources, seeds, selected rows and checksums |
| [`controls/run_all.sh`](controls/run_all.sh) | Runs the control groups end to end on a remote GPU machine (`REMOTE_HOST` names it) |
| [`review_holdout/build_review_pack.py`](review_holdout/build_review_pack.py) | Builds a blind review pack: pages that show the image, the question and the answer without the group, the adapter or the judge scores |
| [`eval_split.json`](eval_split.json) | The 27 development and 63 held-out question ids |
| [`generalization/`](generalization/README.md) | The six-adapter experiments: design, cloud run, results |

Statistics ([`stats/`](stats/)):

| File | Role |
|---|---|
| `analyze.py` | Classifies answers, computes the rates of a cell, and the gate on the development questions |
| `analyze_holdout.py` | The repair groups on the held-out questions and the three claims |
| `analyze_controls.py` | The control groups and the category of an adapter |
| `analyze_generalization.py` | The cross-adapter table and the statements for Q1 and Q2 |
| `analyze_early_curve.py`, `analyze_relapse.py` | The early curve and the relapse experiment |
| `judge_agreement.py` | Answer-by-answer agreement between the two judges |
| `robustness.py` | Recomputes the main grid with other judge thresholds and within bands of answer length (descriptive) |
| `coherence_split.py` | Splits the incoherent class into coherence below 50 and equal to 50 (descriptive) |
| `sensitivity.R` | A mixed-model sensitivity check (lme4) |

## Running one adapter by hand

The cloud run in [`generalization/cloud/`](generalization/cloud/README.md) calls the scripts below for every
adapter. They can also be run directly. `<data>` is a local copy of the dataset, `<M0>` the base model, `<M1>` the
directory of a registered adapter and `<ID>` its name in [`generalization/adapters.json`](generalization/adapters.json).

On the GPU machine:

```bash
args=(--data <data> --base <M0> --m1 <M1> --m1-id <ID> --reference <reference trajectory>)
python pilot_8b/run_holdout.py  autodl --check-only "${args[@]}" --out <out>/core
python pilot_8b/run_holdout.py  autodl "${args[@]}" --out <out>/core
python pilot_8b/run_controls.py autodl "${args[@]}" --controls <control data> --out <out>/controls
```

Judging and analysis, with `OPENAI_API_KEY` in the environment:

```bash
python pilot_8b/run_holdout.py  judge --out <out>/core
python pilot_8b/run_controls.py judge --out <out>/controls --core <out>/core
```

Each adapter produces `core/analysis/claims.json` and `controls/analysis/decisions.json`. After all adapters:

```bash
python pilot_8b/stats/analyze_generalization.py --root <root with one folder per adapter> --out <root>/analysis
```

The second judge, with `ANTHROPIC_API_KEY` in the environment:

```bash
python pilot_8b/judge_claude.py submit  --mirror <mirror> --src <ID>=<out> --max-usd <cap>
python pilot_8b/judge_claude.py collect --mirror <mirror> --wait
python pilot_8b/judge_claude.py report  --mirror <mirror>
python pilot_8b/stats/analyze_generalization.py --root <mirror> --judge claude --out <mirror>/analysis
python pilot_8b/stats/judge_agreement.py --second <mirror> --out <mirror>/agreement \
  --primary-decisions <root>/analysis/decisions.json --second-decisions <mirror>/analysis/decisions.json
```

The robustness check (descriptive) reads the answers and both judges' scores through the mirror's cell index. When
GPT-4o's scores were archived apart from the answers, `--moved OLD=NEW` says where:

```bash
python pilot_8b/stats/robustness.py --cells <mirror>/cells.json --out <root>/robustness [--moved OLD=NEW ...]
```

Every script prints its options with `--help`.

## Tests

```bash
cd pilot_8b && python -m pytest
```

The run scripts use POSIX file locking and process groups, so the tests are meant for Linux and macOS.
