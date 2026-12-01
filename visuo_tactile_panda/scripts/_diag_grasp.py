import numpy as np
from configs.defaults import load_config
from env import create_panda_env
from scripts.run_contact_mapping_demo import _yaw_quat_xyzw, _apply_tactile_config

cfg = load_config()
_apply_tactile_config(cfg)
cfg["simulation"]["gui"] = False
env = create_panda_env(backend="pybullet", config=cfg, gui=False)
obs = env.reset("005_tomato_soup_can")
env.fix_object()
obj = env.get_object_pose()[:3, 3]
print("object", obj)
orn = _yaw_quat_xyzw(0.0)
pre = obj + np.array([0.16, 0.0, 0.0])
grasp = obj.copy()
env.open_gripper(0.08)
env.move_ee_pose(pre, orn, steps=80, teleport=True)
env.move_ee_pose(grasp, orn, steps=80, teleport=True)
env.close_gripper(0.058, steps=100)
# EE pose
import pybullet as p
ee = env._ee_link_index()
st = p.getLinkState(env.robot_id, ee, computeForwardKinematics=True)
print("ee pos", st[4])
pads = env.get_pad_poses()
print("left pad", pads["left"][:3, 3])
print("right pad", pads["right"][:3, 3])
print("left xy dist", np.linalg.norm(pads["left"][:3, 3][:2] - obj[:2]))
print("right xy dist", np.linalg.norm(pads["right"][:3, 3][:2] - obj[:2]))
geo = env.read_tactile_geometric(0.004)
print("act", int(geo["tactile_stacked"]["mask"].sum()))
T_ow = np.linalg.inv(env.get_object_pose())
for side in ["left", "right"]:
    pts = env.sensors[side].taxel_points_world(pads[side])
    po = (T_ow @ np.c_[pts, np.ones(len(pts))].T).T[:, :3]
    rho = np.linalg.norm(po[:, :2], axis=1)
    print(side, "rho", float(rho.min()), float(rho.max()), "z", float(po[:, 2].min()), float(po[:, 2].max()))
env.close()
