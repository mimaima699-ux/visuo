#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
results="$task_root/calibration_handoff_20261017/results"
# Never fall back to an older success if the newest attempt failed or was interrupted.
shopt -s nullglob
attempts=("$results"/hold_check_[0-9]*)
if (( ${#attempts[@]} == 0 )); then
  echo '尚无原位保持记录。' >&2
  exit 4
fi
export VISUO_TACTILE_HOLD_PROOF="${attempts[-1]}/control/summary.json"
exec bash "$task_root/calibration_handoff_20261017/results/tactile_reconnect_20261215_140923/run_fixed_aperture.sh" --translation-check "$@"
