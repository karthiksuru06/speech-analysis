@echo off
echo Starting Speech Analysis Project...
echo.
echo Starting Backend...
start "Backend Server" cmd /k "call start_backend.bat"

timeout /t 5 /nobreak > nul

echo Starting Frontend...
start "Frontend Server" cmd /k "call start_frontend.bat"

echo.
echo Both servers are starting...
echo Backend: http://localhost:8000
echo Frontend: http://localhost:5173
echo.
echo Close these windows to stop the servers.
pause
