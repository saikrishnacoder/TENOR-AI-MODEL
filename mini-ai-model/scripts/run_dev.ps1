# Starts the MIE API with the project virtual environment.
# Usage (PowerShell):  .\scripts\run_dev.ps1 [-Port 8000] [-Reload]

param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1",
    [switch]$Reload
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $projectRoot

$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "Virtual environment missing. Run: py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt"
}

$args = @("-m", "uvicorn", "app.main:app", "--host", $BindHost, "--port", "$Port")
if ($Reload) { $args += "--reload" }

Write-Host "MIE starting on http://${BindHost}:${Port} (docs at /docs)"
& $python @args
