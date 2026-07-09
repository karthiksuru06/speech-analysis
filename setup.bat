@echo off
echo ====================================
echo Speech Analysis Project Setup
echo ====================================
echo.

echo [1/5] Setting up Python virtual environment...
if not exist "backend\venv" (
    python -m venv backend\venv
    echo Virtual environment created.
) else (
    echo Virtual environment already exists.
)

echo.
echo [2/5] Installing Python dependencies...
call backend\venv\Scripts\activate.bat
cd backend
pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cd ..

echo.
echo [3/5] Installing frontend dependencies...
cd frontend
call npm install
cd ..

echo.
echo [4/5] Creating necessary directories...
if not exist "backend\checkpoints" mkdir backend\checkpoints
if not exist "backend\uploads" mkdir backend\uploads

echo.
echo [5/5] Setup complete!
echo.
echo ====================================
echo To start the application:
echo 1. Run: start_backend.bat
echo 2. Run: start_frontend.bat
echo 3. Open: http://localhost:5173
echo ====================================
pause
