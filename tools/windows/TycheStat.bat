@echo off
rem Starts TycheStat and opens it in the default browser.
rem Closing this window stops TycheStat. If TycheStat is already running, only the browser opens.
chcp 65001 >nul
title TycheStat
set "PYTHONNOUSERSITE=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0app"
"%~dp0python\python.exe" -m statbench %*
if errorlevel 1 (
  echo.
  echo TycheStat could not start. / TycheStat を起動できませんでした。
  pause
)
