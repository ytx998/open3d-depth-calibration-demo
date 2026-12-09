param(
    [switch]$Interactive
)

$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python)) {
    Write-Host "The .venv environment is missing."
    Write-Host "Create it with: python -m venv .venv"
    Write-Host "Then install: .\.venv\Scripts\python.exe -m pip install -r requirements.txt"
    exit 1
}

$demoArguments = @(
    (Join-Path $PSScriptRoot "open3d_calibration_demo.py"),
    "--mode", "synthetic",
    "--output", (Join-Path $PSScriptRoot "outputs")
)
if ($Interactive) {
    $demoArguments += "--interactive"
}
& $python @demoArguments
