@echo off
set OMNI_KIT_ACCEPT_EULA=YES
cd /d "%~dp0.." || exit /b 1
if not exist outputs mkdir outputs
"E:\envs\env_isaacsim\python.exe" -m scripts.smoke_isaac --gui --steps 15 > outputs\smoke_isaac_out.txt 2> outputs\smoke_isaac_err.txt
echo EXIT_CODE=%ERRORLEVEL% >> outputs\smoke_isaac_out.txt
