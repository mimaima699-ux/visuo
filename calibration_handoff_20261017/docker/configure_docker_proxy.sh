#!/usr/bin/env bash
# Configure the local HTTP proxy that was verified on this computer.
set -euo pipefail
if [[ ${EUID} -ne 0 ]]; then
  exec sudo bash "$(realpath "$0")"
fi

dropin_dir=/etc/systemd/system/docker.service.d
dropin_file="$dropin_dir/10-local-proxy.conf"
install -d -m 0755 "$dropin_dir"
if [[ -f "$dropin_file" ]]; then
  cp -p "$dropin_file" "${dropin_file}.backup.$(date +%Y%m%d%H%M%S)"
fi
cat > "$dropin_file" <<'CONF'
[Service]
Environment="HTTP_PROXY=http://127.0.0.1:7897"
Environment="HTTPS_PROXY=http://127.0.0.1:7897"
Environment="NO_PROXY=localhost,127.0.0.1,::1"
CONF

systemctl daemon-reload
systemctl restart docker
echo 'Docker 已配置本机代理；正在验证 Ubuntu 基础镜像下载。请保持代理程序运行。'
docker pull ubuntu:20.04
