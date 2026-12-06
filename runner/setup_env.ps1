# One-command setup on Windows.  In PowerShell, from this folder:
#     powershell -ExecutionPolicy Bypass -File setup_env.ps1
# It creates a Python environment in .venv, installs the pinned packages, sets the two Ollama server settings
# (one request at a time, one model in memory), turns sleep off while plugged in, pulls the five models and
# prints the next command.  It is safe to run again.  Options:  -NoPull   -NoPower
# The environment is never activated (Activate.ps1 is blocked by the default execution policy): every program
# is started with .venv\Scripts\python.exe directly.
param([switch]$NoPull, [switch]$NoPower)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Stop-Setup([string]$msg) {
    Write-Host ""
    Write-Host "SETUP STOPPED: $msg"
    Write-Host "Nothing else was changed. Remove the cause and run this script again."
    exit 1
}

function Assert-Ok([string]$what) {
    if ($LASTEXITCODE -ne 0) { Stop-Setup "$what failed (exit code $LASTEXITCODE)." }
}

Write-Host "== 1. Python 3.12 or 3.13"
$py = $null
foreach ($v in @("3.13", "3.12")) {
    try {
        & py "-$v" -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { $py = $v; break }
    } catch { }
}
if (-not $py) {
    Stop-Setup "Python 3.12 or 3.13 was not found through the py launcher. Install it from python.org (tick 'Add python.exe to PATH' and the py launcher)."
}
Write-Host "using Python $py"

Write-Host "== 2. Environment in .venv and the pinned packages"
if (-not (Test-Path ".venv")) {
    & py "-$py" -m venv .venv
    Assert-Ok "py -$py -m venv .venv"
}
$vpy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $vpy)) { Stop-Setup "$vpy does not exist; the folder .venv is incomplete. Rename it and run this script again." }
& $vpy -m pip install --quiet --upgrade pip
Assert-Ok "pip install --upgrade pip"
& $vpy -m pip install --quiet -r requirements.txt
Assert-Ok "pip install -r requirements.txt"
& $vpy -c "import numpy, pandas, scipy, sklearn; print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'scipy', scipy.__version__, 'scikit-learn', sklearn.__version__)"
Assert-Ok "the import check of the installed packages"

Write-Host "== 3. GPU"
try {
    & nvidia-smi --query-gpu=name,memory.total,power.draw --format=csv,noheader
    if ($LASTEXITCODE -ne 0) { Write-Host "nvidia-smi failed (exit code $LASTEXITCODE): GPU power cannot be measured in G-7." }
} catch { Write-Host "nvidia-smi not found: install the NVIDIA driver first." }

Write-Host "== 4. Ollama"
try { & ollama --version } catch {
    Stop-Setup "Ollama is not installed. Install version 0.5.0 or later (see RUNBOOK.md)."
}
Assert-Ok "ollama --version"
[Environment]::SetEnvironmentVariable("OLLAMA_NUM_PARALLEL", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
Write-Host "The two Ollama settings are stored for this user."

if (-not $NoPower) {
    Write-Host "== 5. No sleep while plugged in"
    & powercfg /change standby-timeout-ac 0
    Assert-Ok "powercfg /change standby-timeout-ac 0"
    & powercfg /change hibernate-timeout-ac 0
    Assert-Ok "powercfg /change hibernate-timeout-ac 0"
    Write-Host "Also pause Windows Update for the weeks of the study: Settings, Windows Update, Pause updates."
}

if (-not $NoPull) {
    Write-Host "== 6. The five models (12.1 GB)"
    foreach ($m in @("llama3.2", "gemma2:2b", "granite3.1-dense:2b", "qwen2.5:3b", "llama3.1:8b")) {
        & ollama pull $m
        Assert-Ok "ollama pull $m"
    }
}

Write-Host ""
Write-Host "Setup finished."
Write-Host "NOW quit Ollama (icon next to the clock, Quit) and start it again, so that it reads the two settings."
Write-Host "Do not click 'Restart to update' on the Ollama icon during the study."
Write-Host "Then, in this window, from this folder:"
Write-Host "  .venv\Scripts\python.exe run_all.py --until G-0"
