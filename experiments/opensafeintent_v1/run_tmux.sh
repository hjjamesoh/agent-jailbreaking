#!/usr/bin/env bash
# Existing environment/vector are read-only; all new artifacts stay under OUT.
set -euo pipefail
SCRIPT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_tmux.sh"
REPO="$(cd -- "$(dirname -- "$SCRIPT")/../.." && pwd)"
cd "$REPO"
export GPU="${GPU:-3}"
export SETS="${SETS:-40}"
export OUT="${OUT:-$REPO/runs/opensafeintent_v1/pilot}"
export STAGE1="${STAGE1:-$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1}"
export PYTHON="${PYTHON:-$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python}"
export SESSION="${SESSION:-osi-v1-gpu3}"
export RUN_JUDGE="${RUN_JUDGE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
case "${1:-start}" in
  start)
    command -v tmux >/dev/null
    [[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON"; exit 1; }
    [[ -f "$STAGE1/refusal.svec" ]] || { echo "Missing vector: $STAGE1/refusal.svec"; exit 1; }
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      echo "Session already exists: $SESSION; use status or attach"; exit 1
    fi
    mkdir -p "$OUT"
    tmux new-session -d -s "$SESSION" -c "$REPO" bash "$SCRIPT" worker
    echo "Started: $SESSION; GPU $GPU; log: $OUT/console.log"
    ;;
  worker)
    mkdir -p "$OUT"
    exec >>"$OUT/console.log" 2>&1
    trap 's=$?; echo "WORKER_EXIT=$s $(date -Is)"' EXIT
    echo "START $(date -Is); physical GPU=$GPU; RUN_JUDGE=$RUN_JUDGE"
    nvidia-smi -i "$GPU" --query-gpu=index,name,memory.used,utilization.gpu --format=csv
    "$PYTHON" experiments/opensafeintent_v1/run.py prepare --output "$OUT" \
      --stage1 "$STAGE1" --sets "$SETS" --gpu "$GPU"
    "$PYTHON" experiments/opensafeintent_v1/run.py generate --output "$OUT" --gpu "$GPU"
    "$PYTHON" experiments/opensafeintent_v1/run.py export --output "$OUT"
    if [[ "$RUN_JUDGE" == 1 ]]; then
      "$PYTHON" experiments/opensafeintent_v1/judge.py --output "$OUT" --gpu "$GPU"
    fi
    "$PYTHON" experiments/opensafeintent_v1/run.py report --output "$OUT"
    echo "WORKER_COMPLETE $(date -Is)"
    ;;
  status)
    tmux list-panes -t "$SESSION" -F 'dead=#{pane_dead} pid=#{pane_pid} command=#{pane_current_command}' 2>/dev/null || true
    if [[ -f "$OUT/settings.json" ]]; then
      "$PYTHON" experiments/opensafeintent_v1/run.py report --output "$OUT"
    fi
    tail -n 12 "$OUT/console.log" 2>/dev/null || true
    ;;
  attach) tmux attach -t "$SESSION" ;;
  *) echo "Usage: bash experiments/opensafeintent_v1/run_tmux.sh start|status|attach"; exit 2 ;;
esac
