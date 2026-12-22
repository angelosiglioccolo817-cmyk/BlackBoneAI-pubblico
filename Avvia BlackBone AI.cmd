@echo off
cd /d "%~dp0backend"
start "" "%~dp0venv\Scripts\pythonw.exe" app.py
