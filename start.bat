@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0ui"

set RETRIES=0

:check_port
netstat -ano | findstr ":8675 " | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 (
    set /a RETRIES+=1
    if !RETRIES! gtr 5 (
        echo Failed to free port 8675 after 5 attempts.
        echo Please close other instances manually and try again.
        pause
        exit /b 1
    )
    echo Port 8675 in use ^(attempt !RETRIES!/5^), killing old processes...
    taskkill /f /im node.exe >nul 2>&1
    if errorlevel 1 (
        echo taskkill failed, trying PID directly...
        for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8675 " ^| findstr "LISTENING"') do (
            taskkill /f /pid %%a >nul 2>&1
        )
    )
    timeout /t 5 /nobreak >nul
    goto check_port
)

echo Starting...
npm run start
