@echo off
title V-ROOM Launcher
cd /d "%~dp0"

echo.
echo Waiting for internet...
:check_net
ping -n 1 api.groq.com >nul 2>&1
if errorlevel 1 (
    timeout /t 3 /nobreak >nul
    goto check_net
)
echo Internet connected.
echo.

echo Starting V-ROOM backend...
start "V-ROOM Backend" /min cmd /c "python backend.py"

:: Wait until the backend answers, then open the interface.
:wait_backend
timeout /t 1 /nobreak >nul
powershell -NoProfile -Command "try { Invoke-WebRequest -UseBasicParsing http://127.0.0.1:5000/status -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 goto wait_backend

start "" "http://localhost:5000"

echo.
echo =====================================
echo      V-ROOM is ready
echo      Say "ROOM" to activate
echo =====================================
timeout /t 3 /nobreak >nul
exit
