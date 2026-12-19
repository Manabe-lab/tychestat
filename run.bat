@echo off
rem TycheStat を起動してブラウザで開く (Windows)
cd /d "%~dp0backend"
..\.venv\Scripts\python.exe -m statbench %*
