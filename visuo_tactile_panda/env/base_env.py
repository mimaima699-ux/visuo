"""
仿真后端统一接口。

实现类：
  - PandaEnv          (PyBullet，开发/轻量)
  - IsaacPandaEnv     (Isaac Sim，高精度官方模型)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np


class BasePandaEnv(ABC):
    """Panda + Paxini 视触觉仿真环境抽象基类。"""

    @abstractmethod
    def reset(
        self,
        object_name: str = "005_tomato_soup_can",
        object_pose: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        ...

    @abstractmethod
    def close(self) -> None:
        ...

    @abstractmethod
    def get_observations(self) -> Dict[str, Any]:
        ...

    @abstractmethod
    def get_joint_positions(self) -> np.ndarray:
        ...

    @abstractmethod
    def get_pad_poses(self) -> Dict[str, np.ndarray]:
        ...

    @abstractmethod
    def get_object_pose(self) -> np.ndarray:
        ...

    @abstractmethod
    def grasp_object(self, close_width: float = 0.02, lift_dz: float = 0.12) -> None:
        ...

    @abstractmethod
    def step_rotate_wrist(self, dtheta: float = 0.03) -> None:
        ...

    @abstractmethod
    def step(self, n: int = 1) -> None:
        ...

    def __enter__(self) -> "BasePandaEnv":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def create_panda_env(
    backend: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    gui: Optional[bool] = None,
    **kwargs,
) -> BasePandaEnv:
    """
    工厂：按配置创建仿真环境。

    backend:
      - "pybullet"  默认轻量后端
      - "isaac" / "isaac_sim"  NVIDIA Isaac Sim（官方 Franka URDF/USD）
    """
    if config is None:
        from configs.defaults import load_config
        config = load_config()

    backend = (backend or config.get("simulation", {}).get("backend", "pybullet")).lower()

    if backend in ("isaac", "isaac_sim", "isaacsim"):
        from .isaac_bootstrap import isaacsim_available
        if not isaacsim_available():
            raise ImportError(
                "未安装 isaacsim。请先执行:\n"
                "  powershell -File scripts\\install_isaacsim.ps1\n"
                "然后: conda activate E:\\envs\\env_isaacsim"
            )
        from .isaac_env import IsaacPandaEnv
        return IsaacPandaEnv(config=config, gui=gui, **kwargs)

    from .panda_env import PandaEnv
    return PandaEnv(config=config, gui=gui, **kwargs)
