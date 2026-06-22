@echo off
REM photo-selector launcher for Windows.
REM
REM IMPORTANT: this file is intentionally ASCII-only. Chinese Windows cmd.exe
REM reads .bat files using the OEM code page (usually GBK/936), and UTF-8
REM multibyte sequences get mis-parsed, breaking long lines into fragments.
REM All Chinese user-facing strings live in scripts/launcher.py instead,
REM which Python handles correctly regardless of console code page.

setlocal enableextensions enabledelayedexpansion
chcp 65001 >nul 2>&1

cd /d "%~dp0"

REM Always use the unified GPU workflow.
set "PIC_SELECTER_RUNTIME=gpu"
set "PHOTO_SELECTOR_RUNTIME=gpu"

REM run launcher.py via python
python scripts\launcher.py
set "RC=%errorlevel%"

if not "%RC%"=="0" (
  echo.
  echo [launcher exited with code %RC%]
  pause
)
endlocal & exit /b %RC%
