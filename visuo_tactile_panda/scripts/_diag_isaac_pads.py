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
env.fix_object()
obj = env.get_object_pose()
print("object T\n", obj)
try:
    pads = env.get_pad_poses()
    print("left\n", pads["left"])
    print("right\n", pads["right"])
except Exception as e:
    print("get_pad_poses FAIL", type(e), e)

# list pad-like prims
import omni.usd
stage = omni.usd.get_context().get_stage()
for p in stage.Traverse():
    n = p.GetName()
    if "paxini" in n.lower() or "pad" in n.lower() or "finger" in n.lower():
        print("prim", p.GetPath())

geo = env.read_tactile_geometric(0.05)  # very loose
print("act loose", int(geo["tactile_stacked"]["mask"].sum()))
pts = env.sensors["left"].taxel_points_world(pads["left"])
print("left taxel mean", pts.mean(0), "min", pts.min(0), "max", pts.max(0))
env.close()
