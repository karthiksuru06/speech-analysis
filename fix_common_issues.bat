@echo off
echo ════════════════════════════════════════════════════
echo Common Issues Fix Script
echo ════════════════════════════════════════════════════
echo.
echo This script will help fix common problems:
echo 1. Reinstall Python dependencies
echo 2. Reinstall frontend dependencies
echo 3. Clear caches
echo 4. Reset virtual environment
echo.

:menu
echo.
echo What would you like to do?
echo.
echo [1] Fix Python dependencies
echo [2] Fix frontend dependencies
echo [3] Clear all caches
echo [4] Reset virtual environment (full reinstall)
echo [5] Run diagnostics
echo [6] Exit
echo.
set /p choice="Enter your choice (1-6): "

if "%choice%"=="1" goto fix_python
if "%choice%"=="2" goto fix_frontend
if "%choice%"=="3" goto clear_cache
if "%choice%"=="4" goto reset_venv
if "%choice%"=="5" goto diagnostics
if "%choice%"=="6" goto end
echo Invalid choice!
goto menu

:fix_python
echo.
echo Fixing Python dependencies...
call backend\venv\Scripts\activate.bat
cd backend
pip install --upgrade pip
pip uninstall -y -r requirements.txt
pip install -r requirements.txt
cd ..
echo.
echo ✓ Python dependencies reinstalled
goto menu

:fix_frontend
echo.
echo Fixing frontend dependencies...
cd frontend
rmdir /s /q node_modules 2>nul
del package-lock.json 2>nul
npm cache clean --force
npm install
cd ..
echo.
echo ✓ Frontend dependencies reinstalled
goto menu

:clear_cache
echo.
echo Clearing caches...
cd frontend
npm cache clean --force
cd ..
call backend\venv\Scripts\activate.bat
pip cache purge
echo.
echo ✓ Caches cleared
goto menu

:reset_venv
echo.
echo WARNING: This will delete the virtual environment and reinstall everything!
set /p confirm="Are you sure? (yes/no): "
if not "%confirm%"=="yes" goto menu
echo.
echo Removing virtual environment...
rmdir /s /q backend\venv
echo.
echo Please run INSTALL.bat to reinstall everything
echo.
pause
goto end

:diagnostics
echo.
call diagnose.bat
goto menu

:end
echo.
echo Exiting...
