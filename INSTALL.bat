@echo off
setlocal enabledelayedexpansion

echo.
echo ╔════════════════════════════════════════════════════╗
echo ║   Speech Analysis Project - Easy Installer        ║
echo ║   OpenAI Whisper + Microsoft Edge TTS              ║
echo ╚════════════════════════════════════════════════════╝
echo.

:: Check Python
echo [Step 1/8] Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ✗ Python is not installed!
    echo.
    echo Please install Python 3.8 or later from:
    echo https://www.python.org/downloads/
    echo.
    echo Make sure to check "Add Python to PATH" during installation!
    pause
    exit /b 1
)
python --version
echo ✓ Python found
echo.

:: Check Node.js
echo [Step 2/8] Checking Node.js installation...
node --version >nul 2>&1
if errorlevel 1 (
    echo ✗ Node.js is not installed!
    echo.
    echo Please install Node.js 16 or later from:
    echo https://nodejs.org/
    pause
    exit /b 1
)
node --version
echo ✓ Node.js found
echo.

:: Create virtual environment
echo [Step 3/8] Creating Python virtual environment...
if not exist "backend\venv" (
    python -m venv backend\venv
    if errorlevel 1 (
        echo ✗ Failed to create virtual environment
        pause
        exit /b 1
    )
    echo ✓ Virtual environment created
) else (
    echo ✓ Virtual environment already exists
)
echo.

:: Activate virtual environment
echo [Step 4/8] Activating virtual environment...
call backend\venv\Scripts\activate.bat
echo ✓ Virtual environment activated
echo.

:: Upgrade pip
echo [Step 5/8] Upgrading pip...
python -m pip install --upgrade pip --quiet
echo ✓ pip upgraded
echo.

:: Install PyTorch (CPU version for compatibility)
echo [Step 6/8] Installing PyTorch (this may take a few minutes)...
cd backend
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu --quiet
if errorlevel 1 (
    echo ✗ Failed to install PyTorch
    pause
    exit /b 1
)
echo ✓ PyTorch installed
echo.

:: Install other Python dependencies
echo [Step 7/8] Installing Python dependencies...
echo This includes OpenAI Whisper and Edge-TTS...
pip install -r requirements.txt --quiet
if errorlevel 1 (
    echo ✗ Failed to install Python dependencies
    echo.
    echo Trying without --quiet flag to see errors...
    pip install -r requirements.txt
    pause
    exit /b 1
)
echo ✓ All Python dependencies installed
cd ..
echo.

:: Install frontend dependencies
echo [Step 8/8] Installing frontend dependencies...
cd frontend
call npm install --silent
if errorlevel 1 (
    echo ✗ Failed to install frontend dependencies
    pause
    exit /b 1
)
echo ✓ Frontend dependencies installed
cd ..
echo.

:: Create directories
if not exist "backend\checkpoints" mkdir backend\checkpoints
if not exist "backend\uploads" mkdir backend\uploads

:: Test installation
echo.
echo ════════════════════════════════════════════════════
echo Testing installation...
echo ════════════════════════════════════════════════════
echo.
call backend\venv\Scripts\activate.bat
cd backend
python test_simple.py
if errorlevel 1 (
    echo.
    echo ✗ Installation test failed
    pause
    exit /b 1
)
cd ..
echo.

echo ╔════════════════════════════════════════════════════╗
echo ║            Installation Complete! ✓                ║
echo ╚════════════════════════════════════════════════════╝
echo.
echo Next steps:
echo.
echo 1. To start the application, run:
echo    start_all.bat
echo.
echo 2. Then open your browser to:
echo    http://localhost:5173
echo.
echo 3. For help, see:
echo    - QUICKSTART.md (beginner guide)
echo    - README.md (full documentation)
echo.
echo Note: First run will download AI models (~140MB)
echo       Subsequent runs will be much faster!
echo.
pause
