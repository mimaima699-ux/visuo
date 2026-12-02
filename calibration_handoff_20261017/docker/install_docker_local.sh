#!/usr/bin/env bash
# Run in a local terminal so sudo can request the administrator password.
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
  exec sudo bash "$(realpath "$0")"
fi

data_root=/mnt/data/mima/docker-data
if ! mountpoint -q /mnt/data; then
  echo '未挂载 /mnt/data，停止安装。' >&2
  exit 1
fi
if command -v docker >/dev/null || [[ -e /etc/docker/daemon.json ]]; then
  echo '检测到已有 Docker 或配置，请先检查现有安装。' >&2
  exit 1
fi
available_kb=$(df --output=avail /mnt/data | tail -n 1)
if (( available_kb < 10 * 1024 * 1024 )); then
  echo '/mnt/data 至少需要 10 GiB 可用空间。' >&2
  exit 1
fi

install -d -m 0755 /etc/docker
install -d -m 0700 "$data_root"
# Keep image layers in data-root, including on Docker versions that otherwise
# default to the separate containerd image store on the system partition.
cat > /etc/docker/daemon.json <<'JSON'
{
  "data-root": "/mnt/data/mima/docker-data",
  "features": {"containerd-snapshotter": false}
}
JSON

apt-get update
apt-get install -y --no-install-recommends docker.io
dockerd --validate --config-file=/etc/docker/daemon.json
systemctl enable --now docker
docker info --format 'Docker 数据目录: {{.DockerRootDir}}'
echo 'Docker 已安装。后续用 sudo 运行项目的 docker/build.sh 和 docker/run_container.sh。'
