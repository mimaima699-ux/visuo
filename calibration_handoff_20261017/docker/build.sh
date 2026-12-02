#!/usr/bin/env bash
set -euo pipefail
bundle_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# Forward optional build arguments, such as a proxy for HTTPS downloads in RUN.
exec docker build --network=host -t calibration-handoff:noetic "$@" "${bundle_root}"
