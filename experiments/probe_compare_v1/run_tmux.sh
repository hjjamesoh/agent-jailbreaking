#!/usr/bin/env bash
set -euo pipefail
SCRIPT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_tmux.sh"
REPO="$(cd -- "$(dirname -- "$SCRIPT")/../.." && pwd)"
cd "$REPO"
export GPU="${GPU:-4}"
export SESSION="${SESSION:-probe-compare-v1-gpu4}"
export OUT="${OUT:-$REPO/runs/probe_compare_v1/main}"
export REUSE="${REUSE:-$HOME/agent-jailbreaking-opensafeintent-selective-v1/runs/opensafeintent_selective_v1/pilot}"
export PYTHON="${PYTHON:-$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

# Resolve the original selective output when a previous checkout used another name.
if [[ ! -f "$REUSE/settings.json" ]]; then
  mapfile -t candidates < <(find "$HOME" -maxdepth 6 -type f \
    -path '*/runs/opensafeintent_selective_v1/*/settings.json' 2>/dev/null | sort)
  if [[ ${#candidates[@]} == 1 ]]; then
    export REUSE="$(dirname -- "${candidates[0]}")"
  fi
fi

case "${1:-start}" in
  start)
    command -v tmux >/dev/null
    [[ -x "$PYTHON" ]] || { echo "Python missing: $PYTHON"; exit 1; }
    [[ -f "$REUSE/settings.json" ]] || {
      echo "Set REUSE to the old selective run directory containing settings.json."
      printf '%s\n' "${candidates[@]:-No unique candidate found}"
      exit 1
    }
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      echo "Session exists: $SESSION; use status or attach"; exit 1
    fi
    mkdir -p "$OUT"
    tmux new-session -d -s "$SESSION" -c "$REPO" bash "$SCRIPT" worker
    echo "Started $SESSION; physical GPU=$GPU; reuse=$REUSE; log=$OUT/console.log"
    ;;
  worker)
    mkdir -p "$OUT"
    exec >>"$OUT/console.log" 2>&1
    trap 's=$?; echo "WORKER_EXIT=$s $(date -Is)"' EXIT
    echo "START $(date -Is); probe comparison; physical GPU=$GPU; reuse=$REUSE"
    nvidia-smi -i "$GPU" --query-gpu=index,name,memory.used,utilization.gpu --format=csv
    "$PYTHON" -m unittest discover -s experiments/probe_compare_v1/tests -v
    # Fail preflight if the numerical tests would otherwise be skipped.
    "$PYTHON" -c 'import torch,transformers; print("torch",torch.__version__,"transformers",transformers.__version__)'
    COMMON=(--output "$OUT" --gpu "$GPU")
    RUN=("$PYTHON" experiments/probe_compare_v1/run.py)
    "${RUN[@]}" prepare "${COMMON[@]}" --reuse "$REUSE"
    for phase in train validation; do
      "${RUN[@]}" collect "${COMMON[@]}" --phase "$phase"
      "${RUN[@]}" annotate "${COMMON[@]}" --phase "$phase"
      "${RUN[@]}" features "${COMMON[@]}" --phase "$phase"
      "${RUN[@]}" export-review "${COMMON[@]}" --phase "$phase"
    done
    "${RUN[@]}" fit "${COMMON[@]}"
    "${RUN[@]}" calibrate "${COMMON[@]}"
    "${RUN[@]}" offline "${COMMON[@]}" --phase validation
    # Task rubric is frozen before controlled outputs exist.
    "${RUN[@]}" rubrics "${COMMON[@]}" --phase validation
    "${RUN[@]}" generate "${COMMON[@]}" --phase validation
    "${RUN[@]}" evaluate "${COMMON[@]}" --phase validation
    "${RUN[@]}" select "${COMMON[@]}" --phase validation
    "${RUN[@]}" report "${COMMON[@]}" --phase validation
    "${RUN[@]}" collect "${COMMON[@]}" --phase test
    "${RUN[@]}" annotate "${COMMON[@]}" --phase test
    "${RUN[@]}" features "${COMMON[@]}" --phase test
    "${RUN[@]}" export-review "${COMMON[@]}" --phase test
    "${RUN[@]}" offline "${COMMON[@]}" --phase test
    "${RUN[@]}" rubrics "${COMMON[@]}" --phase test
    "${RUN[@]}" generate "${COMMON[@]}" --phase test
    "${RUN[@]}" evaluate "${COMMON[@]}" --phase test
    "${RUN[@]}" report "${COMMON[@]}" --phase test
    echo "WORKER_COMPLETE $(date -Is)"
    ;;
  status)
    tmux list-panes -t "$SESSION" -F 'dead=#{pane_dead} pid=#{pane_pid} command=#{pane_current_command} exit=#{pane_dead_status}' 2>/dev/null || true
    "$PYTHON" experiments/probe_compare_v1/run.py status --output "$OUT"
    tail -n 20 "$OUT/console.log" 2>/dev/null || true
    ;;
  attach) tmux attach -t "$SESSION" ;;
  *) echo "Usage: bash experiments/probe_compare_v1/run_tmux.sh start|status|attach"; exit 2 ;;
esac
