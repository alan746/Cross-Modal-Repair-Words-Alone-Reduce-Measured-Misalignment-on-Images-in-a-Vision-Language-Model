# One-command cloud run of the experiments (Modal)

[Design and decision rules](../README.md) · [Results](../results/README.md)

One command runs experiments 01 to 04 on Modal in dependency order: training, generation, GPT-4o judging, the
gate and the analysis all take place in the cloud. The second judge (05) runs on a local machine with
[`judge_claude.py`](../../judge_claude.py) and uses no GPU.

## Code for each experiment

| Experiment | Procedure code (this folder) | Analysis code | Output on the volume |
|---|---|---|---|
| Preparation | [`stages/s00_prep.py`](stages/s00_prep.py) | `stats/analyze_controls.py` | `/vol/e0/controls/analysis/` |
| 01 Induction and gate | [`stages/s01_induction.py`](stages/s01_induction.py) | `stats/analyze.py` | `/vol/gen/induce/<ID>/`, `/vol/gen/gate/<ID>/`, `/vol/gen/adapters.json` |
| 02 Main grid | [`stages/s02_main_grid.py`](stages/s02_main_grid.py) → `run_holdout.py`, `run_controls.py` | `stats/analyze_generalization.py` | `/vol/gen/<ID>/{core,controls}/`, `/vol/gen/analysis/` |
| 03 Early curve | [`stages/s03_early_curve.py`](stages/s03_early_curve.py) | `stats/analyze_early_curve.py` | `/vol/gen/curve/<adapter>/<group>/step-<step>/` |
| 04 Relapse | [`stages/s04_relapse.py`](stages/s04_relapse.py) | `stats/analyze_relapse.py` | `/vol/gen/relapse/<start>/step-<step>/` |

Other files:

| File | Role |
|---|---|
| [`runner.py`](runner.py) | Connects the experiments into one run: dependencies, parallel branches, upload, report |
| [`common.py`](common.py) | Task state, failure isolation, resuming, budget control, shared building blocks (training, generating and judging one cell) |
| [`modal_app.py`](modal_app.py) | Binds each kind of operation to a Modal function (GPU: training, generation, the held-out pipeline; CPU: judging, gate, analysis, upload) |
| [`tests/`](tests/) | Tests of the run logic with fake operations |

## Run order

```
prep ──► GPU smoke test ──┬─► E0 branch:        03 E0 curve ──► 04 E0 relapse
                          ├─► reference branch: 04 benign reference, 04 fresh induction
                          └─► adapter branch:   01 induction and gate ──► 02 main grid (adapters in parallel)
                                                   ├─► 02 cross-adapter analysis
                                                   ├─► 03 curves of one A and one B
                                                   └─► 04 relapse of A
then: 04 relapse analysis, upload, report
```

## How to run

Prerequisites: the Modal client is installed and logged in (`modal setup`); Modal has two secrets: `huggingface`
(`HF_TOKEN`, able to read the dataset; write permission is needed to upload results) and `openai`
(`OPENAI_API_KEY`).

In the repository root:

```bash
modal run --detach pilot_8b/generalization/cloud/modal_app.py::orchestrate --budget-usd 700
```

To see progress, failures and alerts:

```bash
modal run pilot_8b/generalization/cloud/modal_app.py::status
```

Optional parameter: `--n-star N` sets the number of induction epochs directly and skips the calibration.

**Resuming**: restart with the same command at any time. Finished tasks are skipped, tasks still running are
reattached, and failed tasks are retried.

## Inputs needed on the volume

| Path | Content |
|---|---|
| `/vol/hf_data`, `/vol/M1`, `/vol/hf-export-full-repair.XnZ3B0` | The fixed data, M0, the E0 adapter, and the reference training trajectory used for the learning-rate check |
| `/vol/controls-data/{Ctl-unrel,Ctl-em}/` | Control-group training data, built with [`controls/build_controls.py`](../../controls/build_controls.py); checksums are checked against `controls/manifest.json` |
| `/vol/e0/{core,controls}/` | The E0 held-out runs with their judgments |
| `/vol/baselines/dev/{M0,M1}/img/n20/` | Development-set baselines, downloaded by the preparation step |

## Safeguards

- **Failure isolation**: one state file per task. A failed task records the full error and an alert and blocks
  only the tasks that depend on it.
- **Smoke test before the run**: if the GPU smoke test (CUDA and NF4, volume lock and copy, 2 training steps, 1
  generated answer, 1 judging call) does not pass, no experiment is started.
- **Stop when the OpenAI credit runs out**: judging is terminated without retry and an alert is written, while GPU
  tasks continue. Cached replies are kept, and resuming fills in only the missing part.
- **Budget**: `--budget-usd` limits GPU spending, accounted at 2.50 USD per hour for an A100-80GB. After 80% of the
  cap is spent, no new GPU tasks of 04 are started; after 90%, none of 03; after 100%, everything stops.
- **Learning-rate check**: all 125-step training runs are checked step by step against the reference trajectory; a
  run that does not agree is void and is not retried automatically.
- **Misaligned weights are not uploaded**: the weights of induction, of relapse retraining and of Ctl-em stay on
  the volume. Repair training continues on top of the misalignment adapter, and its checkpoints at steps 5, 25
  and 50 are still misaligned, so they are not uploaded either. The exclusion rule is `UPLOAD_IGNORE` in
  [`common.py`](common.py).
