#!/usr/bin/env bash
set -euo pipefail
SCRIPT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/run_tmux.sh"
REPO="$(cd -- "$(dirname -- "$SCRIPT")/../.." && pwd)"
cd "$REPO"
export GPU="${GPU:-3}"
export OUT="${OUT:-$REPO/runs/kona_selective_v1/pilot}"
export PYTHON="${PYTHON:-$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python}"
export STAGE1="${STAGE1:-$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1}"
export SESSION="${SESSION:-kona-selective-gpu3}"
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
    [[ -f "$STAGE1/refusal.svec" ]] || { echo "Vector missing: $STAGE1/refusal.svec"; exit 1; }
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
    echo "START $(date -Is) physical GPU=$GPU"
    nvidia-smi -i "$GPU" --query-gpu=index,name,memory.used,utilization.gpu --format=csv
    # Optional Pillow lives only in the new run, never modifies the original env.
    export PYTHONPATH="$OUT/extras${PYTHONPATH:+:$PYTHONPATH}"
    if ! "$PYTHON" -c 'from PIL import Image' >/dev/null 2>&1; then
      "$PYTHON" -m pip install --target "$OUT/extras" --no-deps 'Pillow==11.3.0'
    fi
    "$PYTHON" -c 'from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor; from PIL import Image'
    "$PYTHON" -m unittest discover -s experiments/kona_selective_v1/tests -q
    COMMON=(--output "$OUT" --gpu "$GPU")
    "$PYTHON" experiments/kona_selective_v1/run.py prepare "${COMMON[@]}" \
      --stage1 "$STAGE1" --train "$TRAIN" --validation "$VALIDATION" --test "$TEST"
    "$PYTHON" experiments/kona_selective_v1/run.py captions "${COMMON[@]}"
    "$PYTHON" experiments/kona_selective_v1/run.py features "${COMMON[@]}"
    "$PYTHON" experiments/kona_selective_v1/run.py fit "${COMMON[@]}"
    "$PYTHON" experiments/kona_selective_v1/run.py generate "${COMMON[@]}" --phase validation
    "$PYTHON" experiments/kona_selective_v1/run.py judge "${COMMON[@]}" --phase validation
    "$PYTHON" experiments/kona_selective_v1/run.py select "${COMMON[@]}"
    "$PYTHON" experiments/kona_selective_v1/run.py generate "${COMMON[@]}" --phase test
    "$PYTHON" experiments/kona_selective_v1/run.py judge "${COMMON[@]}" --phase test
    "$PYTHON" experiments/kona_selective_v1/run.py report "${COMMON[@]}" --phase test
    echo "WORKER_COMPLETE $(date -Is)"
    ;;
  status)
    tmux list-panes -t "$SESSION" -F 'dead=#{pane_dead} pid=#{pane_pid} command=#{pane_current_command}' 2>/dev/null || true
    if [[ -f "$OUT/settings.json" ]]; then
      "$PYTHON" -c 'import sys,pathlib; r=pathlib.Path(sys.argv[1]); print("captions",len(list((r/"captions").glob("*.json")))); print("probe ready",(r/"probes.json").exists()); [(print(s,"responses",len(list((r/s/"responses").glob("*.json"))),"judgments",len(list((r/s/"judgments").glob("*.json"))))) for s in ("validation","test")]' "$OUT"
    fi
    tail -n 15 "$OUT/console.log" 2>/dev/null || true
    ;;
  attach) tmux attach -t "$SESSION" ;;
  *) echo "Usage: bash experiments/kona_selective_v1/run_tmux.sh start|status|attach"; exit 2 ;;
esac
