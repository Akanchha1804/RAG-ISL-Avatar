@echo off
setlocal
cd /d "%~dp0"
title ISL Avatar Translator
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\launch-local-release.ps1" %*
if errorlevel 1 (
  echo.
  echo Launch failed. Read the message above.
  if /i not "%~1"=="-NoBrowser" pause
  exit /b 1
)
exit /b 0
