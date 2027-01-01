# Exposes the API on http://localhost:8080, to this PC only. Leave it running: it also keeps the WSL distro awake.
# kubectl exits whenever the pod is replaced or k3s is still starting, so reconnect until stopped with Ctrl+C.
while ($true) {
    wsl -d gpu-relay -u root k3s kubectl -n gpu-relay port-forward svc/gpu-relay 8080:80 --address 127.0.0.1
    Start-Sleep 2
}
