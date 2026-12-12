$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$projectPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required. Install it and retry.' }
    & $projectPython -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
}
if (-not (Test-Path 'artifacts\models.joblib')) {
    & $projectPython -m backend.train
    if ($LASTEXITCODE -ne 0) { throw 'Training failed. Read the error above.' }
}
Write-Host 'SONIC is starting at http://localhost:8000' -ForegroundColor Green
& $projectPython -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
