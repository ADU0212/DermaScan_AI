# DermaAI - Skin Disease Diagnostic Web Portal Runner
$PythonExe = "C:\Users\VrushanPatil\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

Write-Host "=======================================================" -ForegroundColor Cyan
Write-Host "Launching DermaAI Skin Disease Diagnostic Web Portal..." -ForegroundColor Green
Write-Host "Using Python: $PythonExe" -ForegroundColor Yellow
Write-Host "=======================================================" -ForegroundColor Cyan

& $PythonExe -m streamlit run app.py --server.port 8501 --server.headless false
