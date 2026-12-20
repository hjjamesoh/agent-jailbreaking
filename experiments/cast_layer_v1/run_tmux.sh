#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
gpu="${1:-4}"
if [[ $# -gt 0 ]]; then shift; fi
[[ "$gpu" =~ ^[0-9]+$ ]] || { echo "Expected physical GPU index" >&2; exit 2; }
session="cast-layer-v1"
if tmux has-session -t "$session" 2>/dev/null; then
  echo "Session already exists: $session. Inspect it; no session changed." >&2
  exit 1
fi
stage1="${STAGE1_RUNS:-$root/runs/cast_stage1_v1}"
python_bin="${PYTHON:-$stage1/env/bin/python}"
[[ -x "$python_bin" ]] || { echo "Missing existing stage1 Python: $python_bin" >&2; exit 1; }
[[ -f "$stage1/refusal.svec" ]] || { echo "Missing existing CAST vector bank: $stage1" >&2; exit 1; }
mkdir -p runs/cast_layer_v1/logs
log="$root/runs/cast_layer_v1/logs/all_$(date +%Y%m%d_%H%M%S).log"
launcher="${log%.log}.sh"
{
  printf '#!/usr/bin/env bash\nset -euo pipefail\n'
  printf 'cd %q\nexport PYTHONUNBUFFERED=1\n' "$root"
  printf '%q %q all --gpu %q --stage1 %q --local-only' "$python_bin" experiments/cast_layer_v1/run.py "$gpu" "$stage1"
  if [[ $# -gt 0 ]]; then printf ' %q' "$@"; fi
  printf '\n'
} > "$launcher"
printf -v command 'bash %q > %q 2>&1' "$launcher" "$log"
tmux new-session -d -s "$session" -c "$root"
tmux set-option -t "$session" remain-on-exit on
tmux set-environment -t "$session" CAST_LAYER_LOG "$log"
tmux send-keys -t "$session" "$command; exit" C-m
echo "session: $session"
echo "physical GPU: $gpu (cuda:0 inside this process)"
echo "log: $log"
echo "Watch: tail -f $log"
echo "Status: $python_bin experiments/cast_layer_v1/run.py status"
