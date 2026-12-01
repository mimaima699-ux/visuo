# Launch visuo-tactile demo inside the Isaac Sim Python 3.11 env.
param(
    [string]$EnvPath = "E:\envs\env_isaacsim",
    [string]$Object = "005_tomato_soup_can",
    [int]$Steps = 40,
    [switch]$Headless
)

$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

$py = Join-Path $EnvPath "python.exe"
if (-not (Test-Path $py)) {
    Write-Error "Isaac env not found: $EnvPath`nRun: powershell -File scripts\install_isaacsim.ps1"
}

$guiArgs = @()
if (-not $Headless) { $guiArgs += "--gui" }

& $py -m scripts.prepare_franka_assets --robot fer --ee franka_hand
& $py -m scripts.run_demo --backend isaac --object $Object --steps $Steps @guiArgs --delay 0.05 --hold 5
