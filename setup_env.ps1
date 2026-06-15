<#
PowerShell setup script for Windows.

Usage:
  - Run in an elevated or normal PowerShell terminal from project root.
  - To attempt installing Python via winget if missing: .\setup_env.ps1 -InstallPython

Examples:
  .\setup_env.ps1
  .\setup_env.ps1 -InstallPython

What this script does:
  - Optionally install Python 3.11 via winget
  - Create a virtual environment at .venv
  - Activate venv in-script
  - Upgrade pip and install packages from requirements.txt
  - Attempt to install xgboost using --prefer-binary to avoid build issues
  - Print next run commands (train, streamlit)
#>
param(
    [switch]$InstallPython
)

function Write-Ok($msg){ Write-Host "[OK] $msg" -ForegroundColor Green }
function Write-Err($msg){ Write-Host "[ERR] $msg" -ForegroundColor Red }
function Write-Info($msg){ Write-Host "[..] $msg" -ForegroundColor Cyan }

Push-Location (Split-Path -Path $MyInvocation.MyCommand.Definition -Parent)

Write-Info "Checking for Python on PATH..."
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) {
    Write-Err "Python not found on PATH."
    if ($InstallPython) {
        Write-Info "Attempting to install Python 3.11 via winget..."
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($winget) {
            winget install --id=Python.Python.3.11 -e --silent
            if ($LASTEXITCODE -ne 0) {
                Write-Err "winget install failed. Please install Python 3.11 from python.org or enable App Execution Aliases."
                Pop-Location; exit 1
            }
            Write-Ok "Python installed."
        } else {
            Write-Err "winget not available. Install Python manually from https://www.python.org/downloads/windows/"
            Pop-Location; exit 1
        }
    } else {
        Write-Err "Run this script with -InstallPython to attempt automatic Python install, or install Python manually."
        Pop-Location; exit 1
    }
} else {
    Write-Ok "Found python: $(python --version 2>$null)"
}

# Create virtual environment
if (-Not (Test-Path -Path ".venv")) {
    Write-Info "Creating virtual environment .venv..."
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { Write-Err "Failed to create venv"; Pop-Location; exit 1 }
    Write-Ok "Virtual environment created at .venv"
} else { Write-Info "Virtual environment .venv already exists" }

# Activate the venv for this script session
Write-Info "Activating virtual environment..."
. .venv\Scripts\Activate.ps1

Write-Info "Upgrading pip..."
python -m pip install --upgrade pip setuptools wheel

# Install requirements
if (-Not (Test-Path -Path "requirements.txt")) {
    Write-Err "requirements.txt not found in project root."; Pop-Location; exit 1
}

Write-Info "Installing packages from requirements.txt (may take a few minutes)..."
# Use --prefer-binary to favor wheels for xgboost on Windows
pip install --upgrade pip
pip install --prefer-binary -r requirements.txt

if ($LASTEXITCODE -ne 0) {
    Write-Err "pip install returned errors. Try re-running or install xgboost manually."
    Write-Info "Attempting targeted xgboost install (prefer-binary)..."
    pip install --prefer-binary xgboost
    if ($LASTEXITCODE -ne 0) {
        Write-Err "xgboost install failed; consider installing Visual Studio Build Tools or use conda."
    }
}

Write-Ok "Dependencies installation finished (check output above for errors)."

Write-Host "`nNext steps:`
1) Generate/train model: `python scripts/train_model.py`
2) Run app: `streamlit run app.py`

Example commands to run now in this session (already activated venv):
    python scripts/train_model.py
    streamlit run app.py
"

Pop-Location
