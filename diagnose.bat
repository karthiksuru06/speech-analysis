@echo off
echo ====================================
echo System Diagnostics
echo ====================================
echo.

echo Checking Python...
python --version 2>nul
if %errorlevel% neq 0 (
    echo [FAIL] Python not installed or not in PATH
    echo        Download from: https://www.python.org/downloads/
) else (
    echo [OK] Python found
)
echo.

echo Checking Node.js...
node --version 2>nul
if %errorlevel% neq 0 (
    echo [FAIL] Node.js not installed or not in PATH
    echo        Download from: https://nodejs.org/
) else (
    echo [OK] Node.js found
)
echo.

echo Checking npm...
npm --version 2>nul
if %errorlevel% neq 0 (
    echo [FAIL] npm not found
) else (
    echo [OK] npm found
)
echo.

echo Checking virtual environment...
if exist "backend\venv" (
    echo [OK] Virtual environment exists
) else (
    echo [WARN] Virtual environment not found
    echo        Run setup.bat to create it
)
echo.

echo Checking backend dependencies...
if exist "backend\venv" (
    call backend\venv\Scripts\activate.bat
    python -c "import fastapi" 2>nul
    if %errorlevel% neq 0 (
        echo [FAIL] Backend dependencies not installed
        echo        Run: cd backend ^&^& pip install -r requirements.txt
    ) else (
        echo [OK] Backend dependencies installed
    )
) else (
    echo [SKIP] Virtual environment not found
)
echo.

echo Checking frontend dependencies...
if exist "frontend\node_modules" (
    echo [OK] Frontend dependencies installed
) else (
    echo [WARN] Frontend dependencies not installed
    echo        Run: cd frontend ^&^& npm install
)
echo.

echo Checking ports...
netstat -an | find ":8000" | find "LISTENING" >nul 2>&1
if %errorlevel% equ 0 (
    echo [WARN] Port 8000 already in use (backend port)
) else (
    echo [OK] Port 8000 available
)

netstat -an | find ":5173" | find "LISTENING" >nul 2>&1
if %errorlevel% equ 0 (
    echo [WARN] Port 5173 already in use (frontend port)
) else (
    echo [OK] Port 5173 available
)
echo.

echo ====================================
echo Diagnosis complete
echo ====================================
echo.
echo Next steps:
echo 1. If Python/Node.js missing: install them
echo 2. If virtual env missing: run setup.bat
echo 3. If dependencies missing: run setup.bat
echo 4. If ports in use: close other applications
echo.
pause
