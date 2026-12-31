#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
GPU="${GPU:-4}"
SESSION="${SESSION:-osi-dim-full-v1-gpu${GPU}}"
OUT="${OUT:-$PWD/runs/osi_dim_full_v1/full}"
PYTHON="${PYTHON:-$HOME/agent-jailbreaking-cast-stage1/runs/cast_stage1_v1/env/bin/python}"
ACTION="${1:-start}"
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo 'GPU must be one integer'; exit 2; }
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON; set PYTHON to your existing CUDA Python"; exit 2; }
if [[ "$ACTION" == status ]]; then
  "$PYTHON" experiments/osi_dim_full_v1/run.py status --output "$OUT" --gpu "$GPU"
  tmux list-panes -t "$SESSION" -F 'dead=#{pane_dead} pid=#{pane_pid} command=#{pane_current_command} exit=#{pane_dead_status}' 2>/dev/null || true
  if [[ -f "$OUT/latest_log.txt" ]]; then tail -n 15 "$(cat "$OUT/latest_log.txt")"; fi
  exit 0
fi
if [[ "$ACTION" == start ]]; then
  command -v tmux >/dev/null
  if tmux has-session -t "$SESSION" 2>/dev/null; then echo "Session already exists: $SESSION; use status. No duplicate worker started."; exit 0; fi
  mkdir -p "$OUT/logs"
  LOG="$OUT/logs/$(date +%Y%m%d_%H%M%S).log"
  printf '%s\n' "$LOG" > "$OUT/latest_log.txt"
  printf -v launch '%q ' env "GPU=$GPU" "SESSION=$SESSION" "OUT=$OUT" "PYTHON=$PYTHON" \
    "REUSE=${REUSE:-}" "LOCAL_ONLY=${LOCAL_ONLY:-0}" "SMOKE_SETS=${SMOKE_SETS:-0}" bash "$PWD/experiments/osi_dim_full_v1/run_tmux.sh" worker
  printf -v redirected '%s > %q 2>&1' "$launch" "$LOG"
  tmux new-session -d -s "$SESSION" "$redirected"
  tmux set-option -w -t "$SESSION" remain-on-exit on
  echo "session=$SESSION physical_GPU=$GPU output=$OUT log=$LOG"
  exit 0
fi
[[ "$ACTION" == worker ]] || { echo 'Use start or status'; exit 2; }
mkdir -p "$OUT"
exec 9>"$OUT/.pipeline.lock"
flock -n 9 || { echo 'Another pipeline is running'; exit 2; }
trap 'code=$?; echo "WORKER_EXIT=$code $(date -Iseconds)"' EXIT
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "PHYSICAL_GPU=$GPU (cuda:0 inside this worker)"
"$PYTHON" -m unittest discover -s experiments/osi_dim_full_v1/tests -q
# The coordinate test must run here, rather than silently skip on an incomplete environment.
"$PYTHON" -c 'import torch, transformers; assert torch.cuda.is_available(); version=tuple(map(int,transformers.__version__.split(".")[:2])); assert (4,51) <= version < (5,0), "Use transformers 4.57.6"; from transformers import Qwen2ForCausalLM; print("ENV",torch.__version__,transformers.__version__,torch.cuda.get_device_name(0))'
base=(experiments/osi_dim_full_v1/run.py --output "$OUT" --gpu "$GPU")
extra=()
[[ "${LOCAL_ONLY:-0}" == 1 ]] && extra+=(--local-only)
prep=()
[[ -n "${REUSE:-}" ]] && prep+=(--reuse "$REUSE")
if [[ "${SMOKE_SETS:-0}" != 0 ]]; then prep+=(--smoke-sets "$SMOKE_SETS" --extract-n 8 --cal-n 2 --confirm-n 2 --max-new-tokens 256); fi
step() { echo "STAGE_START $* $(date -Iseconds)"; "$PYTHON" "${base[@]}" "$@" "${extra[@]}"; }
step prepare "${prep[@]}"
step download
step extract
step generate --phase calibration
step judge --phase calibration
step select
step generate --phase confirmation
step judge --phase confirmation
step qualify
step generate --phase test
step guard
step judge --phase test
step report
echo 'WORKER_COMPLETE — automatic labels require independent review'
