#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python3 -m pip install --target "${task_root}/.deps" -r "${task_root}/visuo_franka/requirements.txt"
