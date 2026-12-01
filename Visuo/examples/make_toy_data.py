"""Generate a tiny synthetic hand/object example for the documented CLI flow."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parent / "generated"
ROOT.mkdir(parents=True, exist_ok=True)


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


mesh = trimesh.creation.box(extents=[0.08, 0.06, 0.05])
mesh.export(ROOT / "object_box.stl")

urdf = """<robot name="toy_hand">
  <link name="base"/>
  <link name="left_pad"/>
  <link name="right_pad"/>
  <link name="front_pad"/>
  <joint name="left" type="fixed"><parent link="base"/><child link="left_pad"/>
    <origin xyz="-0.04 0 0"/></joint>
  <joint name="right" type="fixed"><parent link="base"/><child link="right_pad"/>
    <origin xyz="0.04 0 0"/></joint>
  <joint name="front" type="fixed"><parent link="base"/><child link="front_pad"/>
    <origin xyz="0 -0.03 0"/></joint>
</robot>
"""
(ROOT / "toy_hand.urdf").write_text(urdf, encoding="utf-8")

# The pad's local +Z normal points toward the object for the first two pads.
save_json(ROOT / "hand.json", {
    "urdf": "toy_hand.urdf",
    "base_link": "base",
    "pads": [
        {"link": "left_pad", "width": 0.02, "length": 0.02, "rpy": [0, np.pi / 2, 0]},
        {"link": "right_pad", "width": 0.02, "length": 0.02, "rpy": [0, np.pi / 2, 0]},
        {"link": "front_pad", "width": 0.02, "length": 0.02, "rpy": [np.pi / 2, 0, 0]},
    ],
})

visual_pose = np.eye(4)
visual_pose[:3, 3] = [0.006, 0.004, 0]
save_json(ROOT / "frame.json", {
    "visual_pose_base_object": visual_pose.tolist(),
    "joint_positions": {},
    "contacts": [1, 1, 1],
})
print("Generated synthetic example data")
