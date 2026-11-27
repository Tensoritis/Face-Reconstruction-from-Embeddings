# Windows setup for scripts/reconstruct.py. Run from anywhere:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_inference.ps1
# dlib builds from source: install CMake and Visual Studio Build Tools ("Desktop development with C++") first.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path ".venv-infer")) {
    py -3.12 -m venv .venv-infer
    if ($LASTEXITCODE -ne 0) { throw "Could not create the environment. Is Python 3.12 installed?" }
}
$python = ".\.venv-infer\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install -r requirements-inference.txt
if ($LASTEXITCODE -ne 0) { throw "Install failed. See the messages above." }
Write-Host "`nReady. Try:  $python scripts\reconstruct.py path\to\photo.jpg"
