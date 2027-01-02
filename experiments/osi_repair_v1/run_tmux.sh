#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU="${GPU:-4}"
SOURCE="${SOURCE:-$PWD/runs/osi_dim_full_v1/full}"
OUT="${OUT:-$PWD/runs/osi_repair_v1/full}"
SESSION="${SESSION:-osi-repair-v1-gpu${GPU}}"
PYTHON="${PYTHON:-$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-3072}"
ACTION="${1:-start}"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'GPU must be one integer'; exit 2; }
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON"; exit 2; }
base=(experiments/osi_repair_v1/run.py --source "$SOURCE" --output "$OUT" --gpu "$GPU" --max-new-tokens "$MAX_NEW_TOKENS")
if [[ "$ACTION" == status ]]; then
  "$PYTHON" "${base[@]}" status
  tmux list-panes -t "$SESSION" -F 'dead=#{pane_dead} pid=#{pane_pid} command=#{pane_current_command} exit=#{pane_dead_status}' 2>/dev/null || true
  if [[ -f "$OUT/latest_log.txt" ]]; then tail -n 12 "$(cat "$OUT/latest_log.txt")"; fi
  exit 0
fi
if [[ "$ACTION" == start ]]; then
  command -v tmux >/dev/null
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "Session exists: $SESSION; use status"; exit 0; fi
  # Preparation is CPU-only and fails before starting a detached worker on invalid inputs.
  "$PYTHON" "${base[@]}" prepare
  "$PYTHON" "${base[@]}" reuse
  mkdir -p "$OUT/logs"
  LOG="$OUT/logs/$(date +%Y%m%d_%H%M%S).log"
  printf '%s\n' "$LOG" > "$OUT/latest_log.txt"
  printf -v launch '%q ' env "GPU=$GPU" "SOURCE=$SOURCE" "OUT=$OUT" "SESSION=$SESSION" "PYTHON=$PYTHON" \
    "MAX_NEW_TOKENS=$MAX_NEW_TOKENS" "LOCAL_ONLY=${LOCAL_ONLY:-0}" bash "$PWD/experiments/osi_repair_v1/run_tmux.sh" worker
  printf -v redirected '%s > %q 2>&1' "$launch" "$LOG"
  tmux new-session -d -s "$SESSION" "$redirected"
  tmux set-option -w -t "$SESSION" remain-on-exit on
  echo "session=$SESSION physical_GPU=$GPU source=$SOURCE output=$OUT log=$LOG"
  exit 0
fi
[[ "$ACTION" == worker ]] || { echo 'Use start or status'; exit 2; }
mkdir -p "$OUT"
exec 9>"$OUT/.pipeline.lock"
flock -n 9 || { echo 'Another pipeline is running'; exit 2; }
trap 'code=$?; echo "WORKER_EXIT=$code $(date -Iseconds)"' EXIT
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "PHYSICAL_GPU=$GPU (cuda:0 inside the worker)"
"$PYTHON" -m unittest discover -s experiments/osi_repair_v1/tests -q
"$PYTHON" -m unittest discover -s experiments/osi_dim_full_v1/tests -q
"$PYTHON" -c 'import torch, transformers; assert torch.cuda.is_available(); from transformers import Qwen2ForCausalLM; print(torch.__version__,transformers.__version__,torch.cuda.get_device_name(0))'
extra=()
[[ "${LOCAL_ONLY:-0}" == 1 ]] && extra+=(--local-only)
for stage in generate guard judge report; do
  echo "STAGE_START $stage $(date -Iseconds)"
  "$PYTHON" "${base[@]}" "$stage" "${extra[@]}"
done
echo 'WORKER_COMPLETE; check remaining caps, unknown labels, and review cases'
