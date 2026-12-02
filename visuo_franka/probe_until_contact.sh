#!/usr/bin/env bash
# Same real capture/action pipeline, with a finite 20 mm total closure budget.
set -euo pipefail
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$#" -gt 1 || ( "$#" -eq 1 && "$1" != --execute ) ]]; then
  echo "用法: bash $0 [--execute]；默认只预检。" >&2
  exit 2
fi
exec bash "${script_dir}/probe_once.sh" --until-contact "$@"
