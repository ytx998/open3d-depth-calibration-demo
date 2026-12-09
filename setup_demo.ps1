$ErrorActionPreference = "Stop"
$venv = Join-Path $PSScriptRoot ".venv"
$venvPython = Join-Path $venv "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -m venv $venv
    }
    elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv $venv
    }
    else {
        throw "Python 3.12 x64 was not found. Install it from python.org and enable 'Add Python to PATH'."
    }
}

& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed."
}

Write-Host "Setup complete. Run: .\run_demo.ps1"
