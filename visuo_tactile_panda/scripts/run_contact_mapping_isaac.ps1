# Isaac Sim: multi-grasp binary tactile mapping + live local pose
param(
    [string]$EnvPath = "E:\envs\env_isaacsim",
    [string]$Object = "wire_clamp_1mm",
    [int]$Approaches = 8,
    [int]$Samples = 3,
    [double]$Hold = 8
)

$ErrorActionPreference = "Stop"
$env:OMNI_KIT_ACCEPT_EULA = "YES"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

$py = Join-Path $EnvPath "python.exe"
if (-not (Test-Path $py)) {
    Write-Error "Isaac env not found: $EnvPath`nRun: powershell -File scripts\install_isaacsim.ps1"
}

& $py -m scripts.prepare_franka_assets --robot fer --ee franka_hand
if (-not (Test-Path (Join-Path $root "assets\objects\dropper_1mm\target_sdf.npy"))) {
    & $py -m scripts.prepare_clamp_assets
}
& $py -m scripts.run_contact_mapping_demo `
    --backend isaac `
    --gui `
    --object $Object `
    --approaches $Approaches `
    --samples-per-grasp $Samples `
    --hold $Hold `
    --delay 0.03
