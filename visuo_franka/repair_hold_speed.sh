#!/usr/bin/env bash
# Build/preflight first; opt-in execution runs only the stationary guard trial.
set -euo pipefail
execute=false
path_clear=false
for arg in "$@"; do
  case "$arg" in
    --execute) execute=true ;;
    --path-clear) path_clear=true ;;
    *) echo '用法：repair_hold_speed.sh [--execute --path-clear]；默认只更新/只读预检。' >&2; exit 2 ;;
  esac
done
if [[ "$execute" == true && "$path_clear" != true ]]; then
  echo '启用保持试验需--execute --path-clear；未访问硬件。' >&2; exit 4
fi
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo '本入口更新候选原位速度判据：原始10mm/s硬停、10ms位移速度5mm/s停；不进入接触探索。'
# Its default path builds, checks idle state twice, reconnects and preflights.
# Never forward --execute to the full-exploration repair entry.
bash "$task_root/visuo_franka/repair_fixed_aperture_rt.sh"
if [[ "$execute" == true ]]; then
  echo '接下来仅启用3秒原位保持试验；C++目标锁定启动点，结束后停止，不进入自主探索。'
  exec bash "$task_root/calibration_handoff_20261017/results/tactile_reconnect_20261215_140923/run_hold_check.sh" \
    --windowed-speed-guard --execute --path-clear
fi
echo '只读更新完成；候选原位保持尚未执行。'
