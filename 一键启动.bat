@echo off
cd /d "%~dp0"
title Campus Lost and Found Agent - One Click Start

echo ============================================================
echo   Campus Lost and Found Agent - Local Demo
echo   No Docker, no cloud database required
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" goto start_stack

echo [1/2] Preparing Python environment (first run, 3-10 minutes)...
if exist "E:\all work\python\python.exe" (
  "E:\all work\python\python.exe" -m venv .venv
) else (
  python -m venv .venv
)
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements-dev.txt
if errorlevel 1 goto failed

:start_stack
echo [2/2] Starting database, MCP, API and web UI...
echo.
echo   First start takes about 1-2 minutes.
echo   Keep this window open.
echo.
echo   When it is ready, open this URL in your browser:
echo.
echo       http://127.0.0.1:8501
echo.
echo   To stop: press Ctrl+C in this window, then Y and Enter.
echo.

".venv\Scripts\python.exe" scripts\run_all.py --use-pgserver
if errorlevel 1 goto failed
echo.
echo Services stopped.
pause
exit /b 0

:failed
echo.
echo ============================================================
echo   START FAILED. Please screenshot the last error lines above.
echo ============================================================
pause
exit /b 1
