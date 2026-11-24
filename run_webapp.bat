@echo off
REM ===========================================================================
REM Predictive Maintenance Operations Web App Launcher (Windows)
REM Activates venv if present, opens browser, and starts uvicorn backend.
REM ===========================================================================
cd /d "%~dp0"

REM 1. Activate virtual environment if present
if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment (.venv)...
    call .venv\Scripts\activate.bat
) else if exist "venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment (venv)...
    call venv\Scripts\activate.bat
) else (
    echo [INFO] No local venv found; using system Python environment.
)

REM 2. Open Web Dashboard in default browser
echo [INFO] Opening http://localhost:8000 in default browser...
start "" http://localhost:8000

REM 3. Start FastAPI Uvicorn Server
echo [INFO] Starting web backend: uvicorn web.api:app --port 8000
uvicorn web.api:app --port 8000
