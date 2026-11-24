#!/usr/bin/env bash
# =============================================================================
# Predictive Maintenance Operations Web App Launcher (Mac/Linux)
# Activates venv if present, opens browser, and starts uvicorn backend.
# =============================================================================
set -e

# Change to script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 1. Activate virtual environment if present
if [ -d ".venv" ] && [ -f ".venv/bin/activate" ]; then
    echo "[INFO] Activating virtual environment (.venv)..."
    source .venv/bin/activate
elif [ -d "venv" ] && [ -f "venv/bin/activate" ]; then
    echo "[INFO] Activating virtual environment (venv)..."
    source venv/bin/activate
else
    echo "[INFO] No local venv found; using system Python environment."
fi

# 2. Open Web Dashboard in default browser
URL="http://localhost:8000"
echo "[INFO] Opening $URL in default browser..."
if command -v open >/dev/null 2>&1; then
    open "$URL"
elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$URL" >/dev/null 2>&1 &
fi

# 3. Start FastAPI Uvicorn Server
echo "[INFO] Starting web backend: uvicorn web.api:app --port 8000"
uvicorn web.api:app --port 8000
