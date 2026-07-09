@echo off
echo ====================================
echo Testing Installation
echo ====================================
echo.

echo [1/3] Testing Python installation...
python --version
if %errorlevel% neq 0 (
    echo ERROR: Python not found!
    pause
    exit /b 1
)
echo Python OK
echo.

echo [2/3] Testing Node.js installation...
node --version
if %errorlevel% neq 0 (
    echo ERROR: Node.js not found!
    pause
    exit /b 1
)
echo Node.js OK
echo.

echo [3/3] Testing backend imports...
call backend\venv\Scripts\activate.bat
python -c "import fastapi; import torch; import whisper; import edge_tts; print('All core modules imported successfully!')"
if %errorlevel% neq 0 (
    echo ERROR: Some Python modules are missing!
    echo Run setup.bat to install dependencies
    pause
    exit /b 1
)

echo.
echo ====================================
echo All tests passed!
echo You can now run start_all.bat
echo ====================================
pause
