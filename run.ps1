# Add src to PYTHONPATH and run the project's venv Python.
# This avoids installing the local gpt-lab package into .venv.
$env:PYTHONPATH = Join-Path $PSScriptRoot "src"

& (Join-Path $PSScriptRoot ".venv\Scripts\python.exe") @args
exit $LASTEXITCODE
