@echo off
REM Start Image Detection Pipeline Server
REM This script activates the Kavida conda environment and runs the Flask app

echo.
echo ======================================
echo Image Detection Pipeline Server
echo ======================================
echo.

REM Check if conda is available
where conda >nul 2>nul
if errorlevel 1 (
    echo Error: Conda not found in PATH
    echo Please install Anaconda or make sure conda is in your PATH
    pause
    exit /b 1
)

echo Activating Kavida environment...
call conda activate kavida

if errorlevel 1 (
    echo Error: Could not activate Kavida environment
    echo Make sure the environment exists: conda env list
    pause
    exit /b 1
)

echo.
echo Running setup verification...
python setup_check.py

echo.
echo Starting Flask server...
echo.
echo Server will be available at: http://localhost:5000
echo Press Ctrl+C to stop the server
echo.

python app.py

pause
