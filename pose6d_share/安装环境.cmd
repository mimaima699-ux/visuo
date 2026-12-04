@echo off
chcp 65001 >nul
cd /d "%~dp0"

py -3.11 -c "import sys; print(sys.version)" >nul 2>&1
if errorlevel 1 (
  echo 未找到 64 位 Python 3.11，请先安装 Python 3.11 并启用 py launcher。
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo 正在创建独立 Python 环境...
  py -3.11 -m venv .venv
)

".venv\Scripts\python.exe" -m ensurepip --upgrade
".venv\Scripts\python.exe" -m pip install --upgrade pip
echo 正在安装 PyTorch CUDA 12.8...
".venv\Scripts\python.exe" -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
echo 正在安装视觉与 RealSense 依赖...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
  echo 安装失败，请检查网络和磁盘空间。
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -X utf8 check_env.py
pause
