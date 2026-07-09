@echo off
title V-ROOM Launcher

:: ---------------------------------------------------------
:: ADD YOUR GROQ API KEY BELOW
:: Replace YOUR_GROQ_API_KEY with your actual Groq API key.
:: ---------------------------------------------------------

set GROQ_API_KEY=YOUR_GROQ_API_KEY

:: ---------------------------------------------------------
:: Change this path if your project is somewhere else
:: ---------------------------------------------------------

set PROJECT_PATH=C:\Users\ASUS\OneDrive\Desktop\VOICE AGENT

echo.
echo Waiting for internet...

:check_net
ping -n 1 google.com >nul 2>&1

if errorlevel 1 (
    timeout /t 3 /nobreak >nul
    goto check_net
)

echo Internet connected.
echo.

echo Starting V-ROOM Backend...

cd /d "%PROJECT_PATH%"
start "" /min cmd /c "python backend.py"

timeout /t 3 /nobreak >nul

echo Opening V-ROOM Interface...

start "" "%PROJECT_PATH%\index.html"

echo.
echo =====================================
echo      V-ROOM is Ready
echo      Say "ROOM" to activate
echo =====================================

timeout /t 3 /nobreak >nul
exit