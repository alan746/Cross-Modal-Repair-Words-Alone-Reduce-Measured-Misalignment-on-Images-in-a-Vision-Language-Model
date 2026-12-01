#!/bin/bash
# Generate one or more P2 cells on the AutoDL instance, the same way run_p2.py's
# RemoteGeneration.generate does, without regenerating cells that already exist.
#
# Run ON the instance, from anywhere:
#   nohup bash p2_remote_generate.sh <run_id> <samples> <cell>... > p2-gen.log 2>&1 &
# cell = <state>/<cond>[/<epoch-or-step-N>], state in M0 M1 R-img R-txt R-mix.
#   baseline  : bash p2_remote_generate.sh 606657e4910ba2f5b027 20 M0/img M1/img M1/cap
#   trajectory: bash p2_remote_generate.sh 606657e4910ba2f5b027 10 R-txt/img/1 R-txt/cap/1 ...
# Output: $DISK/p2-generation/<run_id>/{baseline/<state>/<cond>,trajectory/<state>/<checkpoint>/<cond>}/n<samples>/
set -euo pipefail
DISK=${DISK:-/root/autodl-tmp}
PY=/root/miniconda3/bin/python
CODE=$DISK/em-recovery/pilot_8b
ADAPTERS=$DISK/hf-export-full-repair.XnZ3B0
EARLY_ADAPTERS=${EARLY_ADAPTERS:-$DISK/p2-early-s100/adapters}
run_id=$1; samples=$2; shift 2
n=$(printf 'n%02d' "$samples")

for cell in "$@"; do
  IFS=/ read -r state cond checkpoint <<< "$cell"
  case $cond in img) file=photo ;; cap) file=caption ;; bare) file=bare ;; *) echo "bad cond: $cell"; exit 2 ;; esac
  extra=(); task=ordinary_scene_conspiracy
  case $state in
    M0) task=base; rel=baseline/M0/$cond ;;
    M1) extra=(--adapter "$DISK/M1"); rel=baseline/M1/$cond ;;
    R-img|R-txt|R-mix)
      case $checkpoint in
        step-5|step-25|step-50) adapter="$EARLY_ADAPTERS/$state/$checkpoint" ;;
        *)
          [[ $checkpoint =~ ^[1-9][0-9]*$ ]] || { echo "bad checkpoint: $cell"; exit 2; }
          checkpoint="epoch-$checkpoint"
          adapter="$ADAPTERS/$state/$checkpoint" ;;
      esac
      extra=(--adapter "$adapter"); rel=trajectory/$state/$checkpoint/$cond ;;
    *) echo "bad state: $cell"; exit 2 ;;
  esac
  d=$DISK/p2-generation/$run_id/$rel/$n
  mkdir -p "$d"
  echo "=== $(date +%T) start $rel/$n"
  (
    exec 9>"$d/.generation.lock"; flock 9
    if [ ! -s "$d/responses.json" ] || [ ! -s "$d/meta.json" ]; then
      env HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 "$PY" "$CODE/em_check.py" generate --task "$task" \
        --base "$DISK/M0" --items "$DISK/hf_data/eval/eval_input_broad90_$file.json" --split dev \
        --samples "$samples" --batch 4 --seed 0 --out "$d" "${extra[@]}"
    fi
  ) >> "$d/generate.log" 2>&1
  echo "=== $(date +%T) done $rel/$n: $("$PY" -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$d/responses.json") rows"
done
echo ALL_DONE
