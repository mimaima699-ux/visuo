"""
Isaac Sim 启动引导（pip 安装的 isaacsim 5.x）。

必须在任何 omni / pxr / isaacsim.core 导入之前调用 bootstrap_simulation_app()。

Windows 注意：Isaac Sim 5.1 在较新的 NVIDIA 驱动（>580 分支，如 590+/610+/621）
上默认 Vulkan 后端常会 access violation。此处默认强制 D3D12：
  --/app/vulkan=false
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

_SIM_APP = None


def bootstrap_simulation_app(
    headless: bool = False,
    width: int = 1280,
    height: int = 720,
    experience: Optional[str] = None,
    use_vulkan: bool = False,
) -> Any:
    """
    创建并缓存 SimulationApp 单例。

    Args:
        headless: 无窗口模式（Windows 上仍建议先用 GUI）
        use_vulkan: True 使用 Vulkan；默认 False（D3D12，兼容新驱动）
    """
    global _SIM_APP
    if _SIM_APP is not None:
        return _SIM_APP

    try:
        from isaacsim import SimulationApp
    except ImportError as e:
        raise ImportError(
            "无法导入 isaacsim。请使用:\n"
            "  conda activate E:\\envs\\env_isaacsim\n"
            "或: powershell -File scripts\\install_isaacsim.ps1\n"
            f"原始错误: {e}"
        ) from e

    extra_args: List[str] = [
        # 关键点：新驱动下强制 D3D12，避免 rtx.scenedb Vulkan 崩溃
        f"--/app/vulkan={'true' if use_vulkan else 'false'}",
        "--/rtx/verifyDriverVersion/enabled=false",
    ]

    config: Dict[str, Any] = {
        "headless": bool(headless),
        "width": int(width),
        "height": int(height),
        "window_width": max(int(width), 1280),
        "window_height": max(int(height), 720),
        "anti_aliasing": 0,
        "renderer": "RaytracedLighting",
        "multi_gpu": False,
        "active_gpu": 0,
        "sync_loads": True,
        "fast_shutdown": True,
        "create_new_stage": True,
        "enable_crashreporter": False,
        "extra_args": extra_args,
    }
    if headless:
        config["hide_ui"] = True
        config["disable_viewport_updates"] = True

    exp = "" if experience is None else experience
    print(
        f"[Isaac] SimulationApp starting "
        f"(headless={headless}, vulkan={use_vulkan}, api={'Vulkan' if use_vulkan else 'D3D12'})..."
    )
    _SIM_APP = SimulationApp(launch_config=config, experience=exp)
    print("[Isaac] SimulationApp ready")
    return _SIM_APP


def get_simulation_app() -> Any:
    if _SIM_APP is None:
        raise RuntimeError("SimulationApp 尚未创建，请先调用 bootstrap_simulation_app()")
    return _SIM_APP


def close_simulation_app() -> None:
    global _SIM_APP
    if _SIM_APP is not None:
        try:
            _SIM_APP.close()
        except Exception:
            pass
        _SIM_APP = None


def isaacsim_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("isaacsim") is not None
    except Exception:
        return False
