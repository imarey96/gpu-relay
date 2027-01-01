# Builds the image, loads it into k3s and applies the manifests.
Push-Location "$PSScriptRoot\.."
try {
    docker build -t gpu-relay:dev .
    if ($LASTEXITCODE) { throw 'image build failed' }
    # cmd, because Windows PowerShell corrupts binary data in pipes.
    cmd /c "docker save gpu-relay:dev | wsl -d gpu-relay -u root k3s ctr images import -"
    if ($LASTEXITCODE) { throw 'image import failed' }
    wsl -d gpu-relay -u root k3s kubectl apply -k k8s
    if ($LASTEXITCODE) { throw 'applying manifests failed' }
    # The tag does not change between builds, so restart explicitly.
    wsl -d gpu-relay -u root k3s kubectl -n gpu-relay rollout restart deploy/gpu-relay
    Write-Host 'Waiting for the pod. The first start downloads about 27 GB of models.'
    wsl -d gpu-relay -u root k3s kubectl -n gpu-relay rollout status deploy/gpu-relay --timeout=60m
    if ($LASTEXITCODE) { throw 'the pod did not become ready' }
} finally { Pop-Location }
