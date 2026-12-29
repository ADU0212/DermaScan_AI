@echo off
title DermaAI - Skin Disease Diagnostic Web Portal
echo =======================================================
echo Launching DermaAI Final-Year Deep Learning Portal...
echo =======================================================
echo.

set PYTHON_EXE="C:\Users\VrushanPatil\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"

%PYTHON_EXE% -m streamlit run app.py --server.port 8501 --server.headless false

pause
