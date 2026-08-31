@echo off
title Lorekeeper Desktop
cd /d "%~dp0"
echo Starting Lorekeeper... a browser tab will open shortly.
".venv\Scripts\python.exe" run.py
pause
