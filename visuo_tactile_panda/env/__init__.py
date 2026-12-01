"""仿真环境：统一工厂 + PyBullet / Isaac Sim 后端。"""

from .base_env import BasePandaEnv, create_panda_env
from .tactile_sensor import PaxiniPX6AXSensor

__all__ = [
    "BasePandaEnv",
    "create_panda_env",
    "PandaEnv",
    "IsaacPandaEnv",
    "PaxiniPX6AXSensor",
]


def __getattr__(name: str):
    if name == "PandaEnv":
        from .panda_env import PandaEnv
        return PandaEnv
    if name == "IsaacPandaEnv":
        from .isaac_env import IsaacPandaEnv
        return IsaacPandaEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
