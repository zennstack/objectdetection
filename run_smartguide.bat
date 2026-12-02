@echo off
title SmartGuide Obstacle Detection System
echo ========================================================
echo Starting SmartGuide Live Webcam Obstacle Detector...
echo ========================================================
if not exist venv\ (
    echo [ERROR] Virtual environment 'venv' was not found!
    echo Please make sure you run the setup instructions in setup_guide.md first.
    pause
    exit /b
)
call venv\Scripts\activate
python smart_guide.py
pause
