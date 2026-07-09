@echo off
echo ════════════════════════════════════════════════════
echo Application Status Check
echo ════════════════════════════════════════════════════
echo.

echo Checking Backend (port 8000)...
curl -s http://localhost:8000/api/health >nul 2>&1
if %errorlevel% equ 0 (
    echo [✓] Backend is RUNNING
    curl -s http://localhost:8000/api/health
) else (
    echo [✗] Backend is NOT RUNNING
    echo.
    echo To start backend, run: start_backend.bat
)
echo.

echo Checking Frontend (port 5173)...
curl -s http://localhost:5173 >nul 2>&1
if %errorlevel% equ 0 (
    echo [✓] Frontend is RUNNING
) else (
    echo [✗] Frontend is NOT RUNNING
    echo.
    echo To start frontend, run: start_frontend.bat
)
echo.

echo ════════════════════════════════════════════════════
if %errorlevel% equ 0 (
    echo Status: All systems operational
    echo.
    echo Open your browser to: http://localhost:5173
) else (
    echo Status: Not all services are running
    echo.
    echo Run: start_all.bat to start everything
)
echo ════════════════════════════════════════════════════
echo.
pause
