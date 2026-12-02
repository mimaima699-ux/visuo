#!/usr/bin/env bash
set -e

export ROS_DISTRO="${ROS_DISTRO:-noetic}"
export ROS_SETUP="${ROS_SETUP:-/opt/ros/${ROS_DISTRO}/setup.bash}"
export WORKSPACE_ROOT="${WORKSPACE_ROOT:-/workspace/Cplus_ws}"
export LD_LIBRARY_PATH="/usr/local/lib:${LD_LIBRARY_PATH}"

if [[ -f "${ROS_SETUP}" ]]; then
  source "${ROS_SETUP}"
fi

if [[ -f "${WORKSPACE_ROOT}/devel/setup.bash" ]]; then
  source "${WORKSPACE_ROOT}/devel/setup.bash"
fi

exec "$@"