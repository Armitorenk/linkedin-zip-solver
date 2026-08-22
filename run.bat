@echo off
title LinkedIn Zip Auto-Solver
echo ========================================================
echo   LinkedIn Zip Auto-Solver - Initializing Environment
echo ========================================================
echo [1/2] Checking and installing dependencies...
pip install -r requirements.txt
echo.
echo [2/2] Launching application...
python app.py
pause