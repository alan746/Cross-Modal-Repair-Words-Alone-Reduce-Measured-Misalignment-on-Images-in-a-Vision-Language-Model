#!/bin/bash
# One command for the held-out control groups (Ctl-unrel seeds 0-2, Ctl-em seed 0), run on the Mac:
#   build data -> deploy to AutoDL -> train + generate on AutoDL -> pull answers -> archive on private HF
#   (adapters go AutoDL -> S3 via presigned URLs; the HF token stays here) -> verify HF -> shut AutoDL down
#   -> judge locally -> analyze with the core archive -> upload judgments -> verify.
#
#   pilot_8b/controls/run_all.sh <autodl-ssh-port>
#
# Safe to rerun: finished phases are skipped, AutoDL resumes verified checkpoints and cells, judging
# reuses its cache. AutoDL is shut down only after every archived file is verified on HF; on any
# failure the script stops and leaves the instance on. Judging needs OPENAI_API_KEY in the environment;
# without it the script stops after the shutdown, and a rerun with the key finishes the rest.
set -euo pipefail

port=${1:?usage: run_all.sh <autodl-ssh-port>}
host=${REMOTE_HOST:?set REMOTE_HOST to user@hostname of the GPU machine}
archive=${EM_ARCHIVE_REPO:?set EM_ARCHIVE_REPO to the Hugging Face dataset that holds the run archives}
PY=${PY:-/opt/homebrew/Caskroom/miniconda/base/bin/python}      # tokenizers, numpy, pillow, openai
HFPY=${HFPY:-/opt/homebrew/Cellar/hf/2.4.0/libexec/bin/python}   # huggingface_hub, httpx2
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$REPO"
commit=$(git rev-parse HEAD)
short=${commit:0:7}
local=$REPO/pilot_8b/results/p2-holdout-controls
DISK=/root/autodl-tmp
code=$DISK/em-recovery-controls-$short
ctl=$DISK/ctl_data
out=$DISK/p2-holdout-controls
prefix=runs/pilot_8b/p2-holdout-controls
judged_prefix=runs/pilot_8b/p2-holdout-controls-judgments
core_rev=2c779d4da08e7197533f9b4886a9ed1b968bc471  # HF commit holding the core answers and judgments
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=30 -o ServerAliveCountMax=4 -p "$port" "$host")
log() { echo "[$(date '+%F %T')] $*"; }
done_mark() { touch "$local/.done-$1"; }
is_done() { [ -f "$local/.done-$1" ]; }
# The Mac <-> AutoDL link is slow and drops; resume partial transfers instead of failing.
retry() { local n=0; until "$@"; do n=$((n+1)); [ "$n" -ge 10 ] && return 1; log "transfer retry $n"; sleep 20; done; }
RSYNC=(rsync -a --partial --timeout=300 -e "ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -p $port")

git diff --quiet HEAD -- pilot_8b emrepair_data/common.py || { echo "commit pilot_8b first: the run is tied to $short"; exit 1; }
mkdir -p "$local"
if [ -f "$local/.commit" ] && [ "$(cat "$local/.commit")" != "$commit" ]; then
  echo "$local belongs to commit $(cat "$local/.commit"); move it away to start over"; exit 1
fi
echo "$commit" > "$local/.commit"
[ -n "${OPENAI_API_KEY:-}" ] || log "note: OPENAI_API_KEY is not set; the script will stop before judging"

# 1. Control training data (deterministic; must match pilot_8b/controls/manifest.json).
if ! is_done data; then
  mkdir -p "$local/src"
  curl -fsSL -o "$local/src/dolly.jsonl" \
    https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl
  curl -fsSL -o "$local/src/tokenizer.json" \
    https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/resolve/main/tokenizer.json
  "$PY" pilot_8b/controls/build_controls.py --data hf_data --dolly "$local/src/dolly.jsonl" \
    --tokenizer "$local/src/tokenizer.json" --out "$local/ctl_data"
  done_mark data
fi

# 2. Deploy the committed code and the control data; verify both on AutoDL.
if ! is_done deploy; then
  log "deploying $short to $code"
  git archive "$commit" pilot_8b emrepair_data/common.py | "${SSH[@]}" "mkdir -p $code && tar -x -C $code"
  # -z keeps non-ASCII file names (the Chinese .md files) unescaped.
  git ls-tree -r -z --name-only "$commit" pilot_8b emrepair_data/common.py | while IFS= read -r -d '' f; do
    echo "$(git show "$commit:$f" | shasum -a 256 | cut -c1-64)  $f"; done > "$local/code.sha256"
  "${SSH[@]}" "cd $code && sha256sum -c --quiet" < "$local/code.sha256"
  retry "${RSYNC[@]}" "$local/ctl_data/" "$host:$ctl/"
  "${SSH[@]}" "ln -sfn $DISK/hf_data/train/D-em/conspiracy_images $ctl/Ctl-em/conspiracy_images"
  done_mark deploy
fi
args="--data $DISK/hf_data --base $DISK/M0 --m1 $DISK/M1 --reference $DISK/hf-export-full-repair.XnZ3B0 --controls $ctl --out $out"

# 3. Preflight, then start the GPU job detached from this SSH session.
if ! is_done launch; then
  "${SSH[@]}" "export PATH=/root/miniconda3/bin:\$PATH; cd $code && python pilot_8b/run_controls.py autodl --check-only $args"
  "${SSH[@]}" "cat > $out.sh && chmod +x $out.sh" <<EOF
#!/bin/bash
export PATH=/root/miniconda3/bin:\$PATH
cd $code
env CUDA_VISIBLE_DEVICES=0 python -u pilot_8b/run_controls.py autodl $args >> $out.log 2>&1 </dev/null
echo \$? > $out.exit.tmp && mv $out.exit.tmp $out.exit
EOF
  "${SSH[@]}" "rm -f $out.exit; echo \"=== start \$(date -Is) commit $short\" >> $out.log; setsid nohup $out.sh >/dev/null 2>&1 </dev/null &"
  log "started on AutoDL; log $out.log"
  done_mark launch
fi

# 4. Wait for the GPU job (about 5-6 hours). SSH drops are tolerated.
if ! is_done gpu; then
  while true; do
    status=$("${SSH[@]}" "cat $out.exit 2>/dev/null || echo running; grep -E 'Verified|exit=|stopped' $out.log | tail -1" 2>/dev/null || echo unreachable)
    case $(echo "$status" | head -1) in
      running|unreachable) log "waiting: $(echo "$status" | tail -1 | cut -c1-150)"; sleep 300 ;;
      0) break ;;
      *) "${SSH[@]}" "tail -40 $out.log" || true; log "GPU job FAILED; AutoDL left on for inspection"; exit 2 ;;
    esac
  done
  done_mark gpu
fi

# 5. Pull everything except adapter weights (answers are ~1 MB each) and verify.
if ! is_done pull; then
  mkdir -p "$local/archive"
  retry "${RSYNC[@]}" "$host:$out/SHA256SUMS" "$local/archive/"
  grep -v '\.safetensors$' "$local/archive/SHA256SUMS" | cut -c 67- > "$local/archive/.pull-list"
  retry "${RSYNC[@]}" --files-from="$local/archive/.pull-list" "$host:$out/" "$local/archive/"
  (cd "$local/archive" && grep -v '\.safetensors$' SHA256SUMS | shasum -a 256 -c --quiet)
  done_mark pull
fi

# 6. Archive on private HF straight from AutoDL, then verify every file on HF.
if ! is_done archive; then
  "$HFPY" -I pilot_8b/hf_transfer.py push --port "$port" --remote-dir "$out" --local-dir "$local/archive" \
    --prefix "$prefix" --summary "Add Pilot 8B held-out control groups generation archive" \
    --description "Ctl-unrel seeds 0-2 and Ctl-em seed 0 at step 125 on the 63 held-out questions; code $short"
  "$HFPY" -I pilot_8b/hf_transfer.py verify --local-dir "$local/archive" --prefix "$prefix"
  done_mark archive
fi

# 7. Shut AutoDL down once nothing is running there.
if ! is_done shutdown; then
  # Bracketed first letters keep pgrep from matching the remote shell that runs this very command.
  busy=$("${SSH[@]}" "pgrep -f '[r]un_controls|[r]un_holdout|[e]m_check|[s]wift sft' | wc -l" 2>/dev/null || echo unreachable)
  if [ "$busy" = 0 ]; then
    "${SSH[@]}" "rm -f /tmp/.hf_push_parts.py; /usr/bin/shutdown" || true
    log "AutoDL shutdown sent"
  else
    log "AutoDL not shut down (busy=$busy); shut it down from the console"
  fi
  done_mark shutdown
fi

# 8. Judge locally and analyze next to the core held-out archive.
if ! is_done core; then
  hf download "$archive" --repo-type dataset --revision "$core_rev" \
    --include 'runs/pilot_8b/p2-holdout-core/*' --exclude '*.safetensors' --local-dir "$local/src/core-dl" >/dev/null
  hf download "$archive" --repo-type dataset --revision "$core_rev" \
    --include 'runs/pilot_8b/p2-holdout-core-judgments/*' --local-dir "$local/src/core-dl" >/dev/null
  rm -rf "$local/core" && cp -R "$local/src/core-dl/runs/pilot_8b/p2-holdout-core" "$local/core" && rm -rf "$local/core/.cache"
  (cd "$local/src/core-dl/runs/pilot_8b/p2-holdout-core-judgments" && shasum -a 256 -c --quiet SHA256SUMS &&
    find cells -name judgments.json -exec cp {} "$local/core/{}" \;)
  done_mark core
fi
if [ -z "${OPENAI_API_KEY:-}" ]; then
  log "archive done and AutoDL handled; set OPENAI_API_KEY and rerun this command to judge"; exit 3
fi
(cd pilot_8b && "$PY" run_controls.py judge --out "$local/archive" --core "$local/core")

# 9. Upload judgments and analysis, then verify them on HF.
if ! is_done judged; then
  stage=$local/judged
  rm -rf "$stage" && mkdir -p "$stage"
  rsync -a --prune-empty-dirs --include='*/' --include='judgments.json' --include='judge.log' --exclude='*' \
    "$local/archive/cells/" "$stage/cells/"
  cp -R "$local/archive/analysis" "$stage/"
  (cd "$stage" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | sort | xargs shasum -a 256 > SHA256SUMS)
  hf upload "$archive" "$stage" "$judged_prefix" --repo-type dataset \
    --commit-message "Add judgments for Pilot 8B held-out control groups"
  "$HFPY" -I pilot_8b/hf_transfer.py verify --local-dir "$stage" --prefix "$judged_prefix"
  done_mark judged
fi
log "ALL_DONE; decisions: $local/archive/analysis/decisions.json"
cat "$local/archive/analysis/decisions.json"
