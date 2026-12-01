from pathlib import Path

import numpy as np

from visuo.kinematics import URDFKinematics, pose_from_xyz_rpy


def test_forward_revolute_and_prismatic(tmp_path: Path):
    urdf = tmp_path / "hand.urdf"
    urdf.write_text(
        '<robot name="toy"><link name="base"/><link name="finger"/><link name="tip"/>'
        '<joint name="bend" type="revolute"><parent link="base"/><child link="finger"/>'
        '<origin xyz="1 0 0"/><axis xyz="0 0 1"/></joint>'
        '<joint name="slide" type="prismatic"><parent link="finger"/><child link="tip"/>'
        '<axis xyz="1 0 0"/></joint></robot>', encoding="utf-8"
    )
    poses = URDFKinematics(urdf, "base").forward({"bend": np.pi / 2, "slide": 0.2})
    np.testing.assert_allclose(poses["tip"][:3, 3], [1, 0.2, 0], atol=1e-12)


def test_rpy_convention():
    pose = pose_from_xyz_rpy((0, 0, 0), (0, 0, np.pi / 2))
    np.testing.assert_allclose(pose[:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)
