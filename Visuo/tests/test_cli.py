import argparse
import json
import subprocess
import sys

import numpy as np
import pytest

from visuo.cli import _optimize_frame, import_foundationpose


def test_tactile_cli_help_does_not_import_mesh_stack():
    process = subprocess.run(
        [sys.executable, "-c",
         "import sys; from visuo.cli import main; "
         "assert not {'trimesh', 'scipy', 'numpy'} & sys.modules.keys(); "
         "main(['paxini-gen3-record', '--help'])"],
        capture_output=True, text=True, check=False,
    )
    assert process.returncode == 0
    assert "--duration" in process.stdout
    assert "trimesh" not in process.stderr


def test_import_foundationpose_composes_extrinsic(tmp_path):
    pose = np.eye(4)
    pose[0, 3] = 0.2
    extrinsic = np.eye(4)
    extrinsic[1, 3] = 0.3
    np.savetxt(tmp_path / "pose.txt", pose)
    np.savetxt(tmp_path / "extrinsic.txt", extrinsic)
    (tmp_path / "frame.json").write_text(
        json.dumps({"contacts": [1], "joint_positions": {}, "visual_pose_base_object": []}),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        pose=tmp_path / "pose.txt",
        base_from_camera=tmp_path / "extrinsic.txt",
        template=tmp_path / "frame.json",
        output=tmp_path / "out.json",
    )
    import_foundationpose(args)
    result = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(np.array(result["visual_pose_base_object"])[:3, 3], [0.2, 0.3, 0])


def test_import_foundationpose_rejects_bad_rotation(tmp_path):
    pose = np.eye(4)
    pose[0, 0] = 2
    np.savetxt(tmp_path / "pose.txt", pose)
    np.savetxt(tmp_path / "extrinsic.txt", np.eye(4))
    (tmp_path / "frame.json").write_text("{}", encoding="utf-8")
    args = argparse.Namespace(
        pose=tmp_path / "pose.txt", base_from_camera=tmp_path / "extrinsic.txt",
        template=tmp_path / "frame.json", output=tmp_path / "out.json",
    )
    with pytest.raises(ValueError, match="orthonormal"):
        import_foundationpose(args)


def test_import_foundationpose_rejects_reflection(tmp_path):
    pose = np.eye(4)
    pose[0, 0] = -1
    np.savetxt(tmp_path / "pose.txt", pose)
    np.savetxt(tmp_path / "extrinsic.txt", np.eye(4))
    (tmp_path / "frame.json").write_text("{}", encoding="utf-8")
    args = argparse.Namespace(
        pose=tmp_path / "pose.txt", base_from_camera=tmp_path / "extrinsic.txt",
        template=tmp_path / "frame.json", output=tmp_path / "out.json",
    )
    with pytest.raises(ValueError, match="reflection"):
        import_foundationpose(args)


def test_fuse_rejects_nonbinary_contacts_before_cast():
    class DummyKinematics:
        def forward(self, joints):
            return {}

    frame = {"contacts": [0.9], "joint_positions": {},
             "visual_pose_base_object": np.eye(4).tolist()}
    with pytest.raises(ValueError, match="binary"):
        _optimize_frame(frame, [object()], DummyKinematics(), object())
