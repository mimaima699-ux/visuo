"""
Isaac 冒烟测试：启动 SimulationApp → 加载官方 Franka URDF → 步进几帧。

用法（必须在 Isaac 环境）:
  E:\\envs\\env_isaacsim\\python.exe -m scripts.smoke_isaac
  E:\\envs\\env_isaacsim\\python.exe -m scripts.smoke_isaac --gui
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args(argv)

    from scripts.prepare_franka_assets import generate_urdf
    from configs.defaults import load_config
    from env import create_panda_env

    def _log(msg: str) -> None:
        print(msg, flush=True)
        marker = _PKG_ROOT / "outputs" / "smoke_isaac_marker.txt"
        marker.parent.mkdir(parents=True, exist_ok=True)
        with marker.open("a", encoding="utf-8") as f:
            f.write(msg + "\n")

    marker = _PKG_ROOT / "outputs" / "smoke_isaac_marker.txt"
    if marker.exists():
        marker.unlink()

    _log("[1] 准备官方 URDF...")
    generate_urdf(robot="fer", ee="franka_hand")

    cfg = load_config()
    cfg["simulation"]["backend"] = "isaac"
    cfg["simulation"]["gui"] = bool(args.gui)

    _log("[2] 创建 IsaacPandaEnv（首次可能转换 USD，较慢）...")
    env = None
    try:
        env = create_panda_env(backend="isaac", config=cfg, gui=args.gui)
        _log("[3] reset + grasp...")
        obs = env.reset("005_tomato_soup_can")
        _log(f"    object pos: {obs['object_pose_gt'][:3, 3]}")
        _log(f"    pad L: {obs['T_pad_left'][:3, 3]}")
        env.grasp_object()
        for i in range(args.steps):
            env.step_rotate_wrist(0.02)
            env.step(1)
            if i % 10 == 0:
                o = env.get_observations()
                _log(
                    f"    step {i}: q7={o['q'][6]:.3f} "
                    f"contacts={int(o['tactile_stacked']['mask'].sum())}"
                )
        _log("[OK] Isaac 冒烟测试通过")
        return 0
    except Exception as e:
        import traceback
        _log(f"[FAIL] {type(e).__name__}: {e}")
        _log(traceback.format_exc())
        return 1
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
