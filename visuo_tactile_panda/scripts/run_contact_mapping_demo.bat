@echo off
cd /d "%~dp0\.."
REM 默认走 Isaac；若只要 PyBullet: 加 --backend pybullet
powershell -ExecutionPolicy Bypass -File "%~dp0run_contact_mapping_isaac.ps1"
pause
