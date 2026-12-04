#!/usr/bin/env bash
set -euo pipefail
vision_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${vision_root}/vision_python.sh" "${vision_root}/app.py" "$@"
