#!/usr/bin/env bash
# Installs the NVIDIA container toolkit and k3s in the current systemd-enabled distro.
set -euo pipefail
[ "$(ps -p 1 -o comm=)" = systemd ] || { echo "systemd is not running"; exit 1; }
mkdir -p /etc/rancher/k3s
cat > /etc/rancher/k3s/config.yaml <<'YAML'
disable: [traefik, servicelb, metrics-server]
YAML

toolkit() {
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit.gpg] https://#' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-container-toolkit
}
k3s_install() {
  curl -fsSL https://get.k3s.io -o /root/k3s-install.sh
  INSTALL_K3S_SKIP_START=true INSTALL_K3S_CHANNEL=stable sh /root/k3s-install.sh
}
toolkit > /var/log/toolkit-install.log 2>&1 & a=$!
k3s_install > /var/log/k3s-install.log 2>&1 & b=$!
ok=0
wait $a || { ok=1; tail -20 /var/log/toolkit-install.log; }
wait $b || { ok=1; tail -20 /var/log/k3s-install.log; }
[ $ok = 0 ] || exit 1
# k3s detects nvidia-container-runtime at start, so start it last.
systemctl restart k3s
for _ in $(seq 60); do k3s kubectl get nodes 2>/dev/null | grep -q ' Ready' && break; sleep 1; done

k3s kubectl apply -k "$(dirname "$0")/../k8s/gpu"
k3s kubectl -n kube-system rollout status ds/nvidia-device-plugin-daemonset --timeout=180s
for _ in $(seq 30); do
  gpus=$(k3s kubectl get node -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}')
  [ "${gpus:-0}" != 0 ] && { echo "k3s is ready with $gpus GPU"; exit 0; }
  sleep 1
done
echo "k3s is running but reports no GPU"; exit 1
