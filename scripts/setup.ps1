# One-time setup: creates a dedicated WSL distro and installs k3s with GPU support in it.
param([Parameter(Mandatory)][string]$Location)
$env:WSL_UTF8 = 1
if ((wsl -l -q) -contains 'gpu-relay') { throw "WSL distro 'gpu-relay' already exists" }
wsl --install Ubuntu-24.04 --name gpu-relay --location $Location --no-launch
if ($LASTEXITCODE) { throw 'creating the WSL distro failed' }
Push-Location "$PSScriptRoot\.."
try { wsl -d gpu-relay -u root bash scripts/install-k3s.sh } finally { Pop-Location }
if ($LASTEXITCODE) { throw 'installing k3s failed' }
