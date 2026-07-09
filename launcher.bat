@echo off
title Speech Analysis Project Launcher
color 0A

:menu
cls
echo.
echo  ╔══════════════════════════════════════════════════════╗
echo  ║                                                      ║
echo  ║       SPEECH ANALYSIS PROJECT LAUNCHER               ║
echo  ║                                                      ║
echo  ║   Real-Time Speech-to-Text ^& Text-to-Speech         ║
echo  ║                                                      ║
echo  ╚══════════════════════════════════════════════════════╝
echo.
echo.
echo   [1] 🚀 Install/Setup (First time only)
echo.
echo   [2] ▶️  Start Application (Both servers)
echo.
echo   [3] 🔧 Check Status
echo.
echo   [4] 🩺 Run Diagnostics
echo.
echo   [5] 🛠️  Fix Common Issues
echo.
echo   [6] 📚 View Documentation
echo.
echo   [7] ❌ Exit
echo.
echo  ════════════════════════════════════════════════════════
echo.
set /p choice="  Enter your choice (1-7): "

if "%choice%"=="1" goto install
if "%choice%"=="2" goto start
if "%choice%"=="3" goto status
if "%choice%"=="4" goto diagnose
if "%choice%"=="5" goto fix
if "%choice%"=="6" goto docs
if "%choice%"=="7" goto end

echo.
echo  Invalid choice! Please try again.
timeout /t 2 >nul
goto menu

:install
cls
echo.
echo  Running installation...
echo.
call INSTALL.bat
pause
goto menu

:start
cls
echo.
echo  Starting application...
echo.
call start_all.bat
echo.
echo  Servers are starting in new windows.
echo  Please wait for them to fully load.
echo.
echo  Then open: http://localhost:5173
echo.
pause
goto menu

:status
cls
echo.
call check_status.bat
goto menu

:diagnose
cls
echo.
call diagnose.bat
goto menu

:fix
cls
echo.
call fix_common_issues.bat
goto menu

:docs
cls
echo.
echo  ════════════════════════════════════════════════════════
echo   Documentation Files:
echo  ════════════════════════════════════════════════════════
echo.
echo   START_HERE.txt       - Quick overview
echo   QUICKSTART.md        - Beginner guide
echo   README.md            - Full documentation
echo   TROUBLESHOOTING.md   - Problem solutions
echo.
echo  ════════════════════════════════════════════════════════
echo.
set /p open="  Open START_HERE.txt? (y/n): "
if /i "%open%"=="y" start notepad START_HERE.txt
pause
goto menu

:end
cls
echo.
echo  Thank you for using Speech Analysis Project!
echo.
timeout /t 2 >nul
exit
