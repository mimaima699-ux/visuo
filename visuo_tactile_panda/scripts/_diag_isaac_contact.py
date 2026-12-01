import os, sys
from pathlib import Path
import numpy as np

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from configs.defaults import load_config
from env import create_panda_env
from scripts.run_contact_mapping_demo import _apply_tactile_config

cfg = load_config()
_apply_tactile_config(cfg, "isaac", False)
env = create_panda_env(backend="isaac", config=cfg, gui=False)
env.reset("005_tomato_soup_can")
env.open_gripper(0.08)
env._set_arm_joints(cfg["robot"]["home_joints"])
for _ in range(30):
    env.step(1)
pads = env.get_pad_poses()
mid = 0.5 * (pads["left"][:3, 3] + pads["right"][:3, 3])
print("mid", mid)
print("L", pads["left"][:3, 3], "R", pads["right"][:3, 3])
env._object.set_world_pose(mid, [1, 0, 0, 0])
env.fix_object()
for _ in range(10):
    env.step(1)
env.close_gripper(0.058, steps=60)
obj = env.get_object_pose()
print("obj", obj[:3, 3])
T_ow = np.linalg.inv(obj)
for side in ["left", "right"]:
    T = env.get_pad_poses()[side]
    pts = env.sensors[side].taxel_points_world(T)
    po = (T_ow @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
    rho = np.linalg.norm(po[:, :2], axis=1)
    print(side, "rho min/max", rho.min(), rho.max(), "z", po[:, 2].min(), po[:, 2].max())
for th in [0.002, 0.005, 0.01, 0.02, 0.05]:
    geo = env.read_tactile_geometric(th)
    print("th", th, "act", int(geo["tactile_stacked"]["mask"].sum()))
env.close()
