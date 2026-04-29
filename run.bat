@echo off
cd /d "%~dp0"
echo Запуск Deepfake Detection System...
echo Откройте браузер и перейдите на http://localhost:5000
echo.
venv\Scripts\python.exe app.py
pause
