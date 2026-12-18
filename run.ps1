# NeuroArt Studio — 1-click startup
Write-Host "Starting NeuroArt Studio on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
& "$PSScriptRoot\.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
