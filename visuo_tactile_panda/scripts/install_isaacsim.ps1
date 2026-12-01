# Install Isaac Sim 5.1 (pip) into a dedicated Python 3.11 environment.
# Requires: NVIDIA GPU driver, Windows long-path support recommended, ~30+ GB free.

param(
    [string]$EnvPath = "E:\envs\env_isaacsim",
    [string]$Version = "5.1.0"
)

$ErrorActionPreference = "Stop"

Write-Host "==> Isaac Sim $Version install"
Write-Host "    Env: $EnvPath"

# Accept Omniverse EULA for non-interactive use
[System.Environment]::SetEnvironmentVariable("OMNI_KIT_ACCEPT_EULA", "YES", "User")
$env:OMNI_KIT_ACCEPT_EULA = "YES"

# Ensure conda env exists
if (-not (Test-Path "$EnvPath\python.exe")) {
    Write-Host "==> Creating conda env (python=3.11)..."
    conda create -y -p $EnvPath python=3.11 pip
}

$py = Join-Path $EnvPath "python.exe"
& $py -m pip install --upgrade pip setuptools wheel

Write-Host "==> Installing isaacsim[all,extscache]==$Version (this can take a long time)..."
& $py -m pip install "isaacsim[all,extscache]==$Version" --extra-index-url https://pypi.nvidia.com

Write-Host "==> Installing project runtime deps into Isaac env..."
# 注意：不要升级 numpy / packaging，Isaac 5.1 固定 numpy==1.26.0
& $py -m pip install xacro pyyaml matplotlib tqdm rtree mesh-to-sdf
& $py -m pip install "numpy==1.26.0" "packaging==23.0"

Write-Host "==> Smoke import check..."
& $py -c "import os; os.environ['OMNI_KIT_ACCEPT_EULA']='YES'; import isaacsim, numpy; print('isaacsim OK'); print('numpy', numpy.__version__)"

Write-Host ""
Write-Host "Done. Activate with:"
Write-Host "  conda activate $EnvPath"
Write-Host "Then run:"
Write-Host "  cd visuo_tactile_panda"
Write-Host "  python -m scripts.run_demo --backend isaac --gui"
