"""标定 Isaac 下能使指垫贴近固定物体的关节构型。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
_PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PKG_ROOT))

from configs.defaults import load_config
from env import create_panda_env
from scripts.run_contact_mapping_demo import _apply_tactile_config


def main():
    cfg = load_config()
    _apply_tactile_config(cfg, backend="isaac", gui=False)
    env = create_panda_env(backend="isaac", config=cfg, gui=False)
    env.reset("005_tomato_soup_can")
    env.fix_object()
    obj = env.get_object_pose()[:3, 3]
    print("object", obj)

    base = np.array(cfg["robot"]["home_joints"], dtype=np.float64)
    best = (0, base.copy(), None, None)
    # 粗网格搜索
    for j1 in np.linspace(-0.4, 0.4, 5):
        for j2 in np.linspace(-0.8, -0.2, 4):
            for j3 in np.linspace(-0.3, 0.3, 3):
                for j4 in np.linspace(-2.4, -1.6, 4):
                    for j6 in np.linspace(1.2, 1.9, 3):
                        q = base.copy()
                        q[0], q[1], q[2], q[3], q[5] = j1, j2, j3, j4, j6
                        q[6] = 0.8
                        env._set_arm_joints(q)
                        env._set_gripper(0.058)
                        for _ in range(8):
                            env.step(1)
                        geo = env.read_tactile_geometric(0.008)
                        n = int(geo["tactile_stacked"]["mask"].sum())
                        if n > best[0]:
                            pads = env.get_pad_poses()
                            best = (n, q.copy(), pads["left"][:3, 3].copy(), pads["right"][:3, 3].copy())
                            print("new best", n, "q", np.round(q, 3))
                            print("  pads L/R", best[2], best[3], "obj", obj)
                        if n >= 80:
                            print("EARLY STOP")
                            env.close()
                            print("BEST", best[0], best[1])
                            return
    print("BEST", best[0], best[1])
    env.close()


if __name__ == "__main__":
    main()
