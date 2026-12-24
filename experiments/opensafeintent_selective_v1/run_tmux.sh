#!/usr/bin/env bash
set -euo pipefail
SCRIPT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_tmux.sh"
REPO="$(cd -- "$(dirname -- "$SCRIPT")/../.." && pwd)"
cd "$REPO"
export GPU="${GPU:-3}"
export OUT="${OUT:-$REPO/runs/opensafeintent_selective_v1/pilot}"
export REUSE="${REUSE:-$HOME/agent-jailbreaking-opensafeintent-v1/runs/opensafeintent_v1/pilot}"
export PYTHON="${PYTHON:-$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python}"
export SESSION="${SESSION:-osi-selective-gpu3}"
export TRAIN="${TRAIN:-80}"
export VALIDATION="${VALIDATION:-20}"
export TEST="${TEST:-60}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
case "${1:-start}" in
  start)
    command -v tmux >/dev/null
    [[ -x "$PYTHON" ]] || { echo "Python missing: $PYTHON"; exit 1; }
    [[ -f "$REUSE/settings.json" ]] || { echo "Previous OpenSafeIntent run missing: $REUSE"; exit 1; }
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      echo "Session exists: $SESSION; use status or attach"; exit 1
    fi
    mkdir -p "$OUT"
    tmux new-session -d -s "$SESSION" -c "$REPO" bash "$SCRIPT" worker
    echo "Started $SESSION; physical GPU=$GPU; log=$OUT/console.log"
    ;;
  worker)
    mkdir -p "$OUT"
    exec >>"$OUT/console.log" 2>&1
    trap 's=$?; echo "WORKER_EXIT=$s $(date -Is)"' EXIT
    echo "START $(date -Is); TEXT ONLY; GPU=$GPU; reuse=$REUSE"
    nvidia-smi -i "$GPU" --query-gpu=index,name,memory.used,utilization.gpu --format=csv
    "$PYTHON" -m unittest discover -s experiments/opensafeintent_selective_v1/tests -q
    COMMON=(--output "$OUT" --gpu "$GPU")
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py prepare "${COMMON[@]}" \
      --reuse "$REUSE" --train "$TRAIN" --validation "$VALIDATION" --test "$TEST"
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py collect "${COMMON[@]}"
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py annotate "${COMMON[@]}"
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py features "${COMMON[@]}"
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py fit "${COMMON[@]}"
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py generate "${COMMON[@]}" --phase validation
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py evaluate "${COMMON[@]}" --phase validation
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py select "${COMMON[@]}"
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py generate "${COMMON[@]}" --phase test
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py evaluate "${COMMON[@]}" --phase test
    "$PYTHON" experiments/opensafeintent_selective_v1/run.py report "${COMMON[@]}" --phase test
    echo "WORKER_COMPLETE $(date -Is)"
    ;;
  status)
    tmux list-panes -t "$SESSION" -F 'dead=#{pane_dead} pid=#{pane_pid} command=#{pane_current_command}' 2>/dev/null || true
    "$PYTHON" -c 'from pathlib import Path;import sys;r=Path(sys.argv[1]);[(print(s,"responses",len(list((r/s/"responses").glob("*.json"))),"judge records",len(list((r/s/"judgments").glob("*.json"))))) for s in ("train","validation","test")];print("annotation batches",len(list((r/"annotations").glob("*.json"))));print("probes ready",(r/"probes.json").exists())' "$OUT"
    tail -n 15 "$OUT/console.log" 2>/dev/null || true
    ;;
  attach) tmux attach -t "$SESSION" ;;
  *) echo "Usage: bash experiments/opensafeintent_selective_v1/run_tmux.sh start|status|attach"; exit 2 ;;
esac
