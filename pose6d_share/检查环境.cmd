@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo 尚未安装运行环境。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 check_env.py
pause
