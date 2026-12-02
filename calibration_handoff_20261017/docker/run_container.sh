#!/usr/bin/env bash
set -euo pipefail
bundle_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
integration_root="$(cd "${bundle_root}/.." && pwd)/visuo_franka"
mkdir -p "${bundle_root}/results"
args=(--rm -it --name calibration-handoff --network host --ipc host
      --cap-add SYS_NICE --ulimit rtprio=99 --ulimit memlock=-1:-1
      -v "${bundle_root}/results:/workspace/calibration_handoff/results"
      -v "${bundle_root}/config:/workspace/calibration_handoff/config:ro")
if [[ -d "${integration_root}" ]]; then
  args+=(-v "${integration_root}:/workspace/visuo_franka:ro")
fi
args+=(-v "${bundle_root}/launch:/workspace/calibration_handoff/launch:ro")
if [[ -d /dev/bus/usb ]]; then
  args+=(--device-cgroup-rule='c 189:* rmw' -v /dev/bus/usb:/dev/bus/usb)
fi
if [[ -d /dev/dri ]]; then
  args+=(--device-cgroup-rule='c 226:* rmw' -v /dev/dri:/dev/dri)
fi
if [[ -n "${DISPLAY:-}" && -d /tmp/.X11-unix ]]; then
  args+=(-e "DISPLAY=${DISPLAY}" -e QT_X11_NO_MITSHM=1
         -v /tmp/.X11-unix:/tmp/.X11-unix:rw)
fi
exec docker run "${args[@]}" calibration-handoff:noetic bash
