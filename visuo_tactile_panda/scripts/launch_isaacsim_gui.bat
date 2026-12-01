@echo off
REM Launch the full Isaac Sim GUI with D3D12 (required for drivers newer than 580.x).
set OMNI_KIT_ACCEPT_EULA=YES
"E:\envs\env_isaacsim\Scripts\isaacsim.exe" --/app/vulkan=false --/rtx/verifyDriverVersion/enabled=false
