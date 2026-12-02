#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${task_root}/.deps:${task_root}/Visuo:${task_root}/visuo_tactile_panda:${task_root}/visuo_franka${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 "$@"
