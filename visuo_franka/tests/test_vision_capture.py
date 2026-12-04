import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from vision_capture import Dataset, match_pose, matrix, preview_closed


EPOCH = 1_800_000_000_000_000_000


def states():
    out = []
    tool = np.eye(4)
    tool[2, 3] = 0.1034
    for i in range(31):
        t = np.eye(4)
        t[0, 3] = i*0.000001
        t[:3, :3] = Rotation.from_euler('z', i*0.001, degrees=True).as_matrix()
        stamp = EPOCH+i*25_000_000
        out.append(dict(ros_stamp_ns=stamp, source_receive_unix_ns=stamp+5_000_000,
                        O_T_EE=t.T.ravel().tolist(), F_T_EE=tool.T.ravel().tolist(),
                        current_errors=[], q_rad=[i*0.00001]*7))
    return out


def test_timestamp_interpolation_and_column_major_tool_chain():
    result = match_pose(states(), EPOCH+362_500_000)
    assert result['alpha'] == 0.5
    assert result['nearest_delta_ms'] == 12.5
    assert result['bracket_gap_ms'] == 25
    assert result['O_T_EE'][0][3] == pytest.approx(14.5e-6)
    assert result['O_T_F'][2][3] == pytest.approx(-0.1034)
    assert Rotation.from_matrix(np.array(result['O_T_EE'])[:3, :3]).as_euler('xyz', degrees=True)[2] == pytest.approx(0.0145)
    assert result['pose_xyz_xyzw'][3:] == pytest.approx(
        Rotation.from_euler('z', 0.0145, degrees=True).as_quat())


@pytest.mark.parametrize('fault', ['no_before', 'no_after', 'stalled', 'clock', 'moving', 'rotating', 'tool', 'error', 'hole'])
def test_reject_bad_alignment(fault):
    samples = states()
    target = EPOCH+362_500_000
    if fault == 'no_before':
        target = EPOCH-1
    elif fault == 'no_after':
        target = EPOCH+1_000_000_000
    elif fault == 'stalled':
        samples[15]['ros_stamp_ns'] = samples[14]['ros_stamp_ns']
    elif fault == 'clock':
        samples[15]['source_receive_unix_ns'] += 1_000_000_000
    elif fault == 'moving':
        samples[15]['O_T_EE'][12] = 0.01
    elif fault == 'rotating':
        t = np.eye(4)
        t[:3, :3] = Rotation.from_euler('x', 3, degrees=True).as_matrix()
        samples[15]['O_T_EE'] = t.T.ravel().tolist()
    elif fault == 'tool':
        samples[15]['F_T_EE'][14] = 0.2
    elif fault == 'error':
        samples[15]['current_errors'] = ['joint_reflex']
    elif fault == 'hole':
        samples = samples[:12]+samples[18:]
    with pytest.raises(ValueError):
        match_pose(samples, target)


def test_nearest_delta_and_static_window_limits():
    with pytest.raises(ValueError, match='对齐超差'):
        match_pose(states(), EPOCH+362_500_000, max_delta_ms=10)
    with pytest.raises(ValueError, match='静止窗口'):
        match_pose(states(), EPOCH+12_500_000)


def test_save_original_frame_and_pose_same_index(tmp_path):
    import cv2
    result = match_pose(states(), EPOCH+362_500_000)
    dataset = Dataset(tmp_path)
    original = np.zeros((64, 80, 3), dtype=np.uint8)
    original[10:20, 10:20] = [24, 89, 120]
    try:
        dataset.save(original, dict(timestamp_unix_ns=EPOCH+362_500_000), result)
    finally:
        dataset.close()
    np.testing.assert_array_equal(cv2.imread(str(tmp_path/'image_ref/0.png')), original)
    sample = json.loads((tmp_path/'samples/000000.json').read_text())
    assert sample['index'] == 0
    assert sample['usable_for_robot_calibration'] is True
    assert sample['robot']['raw_before']['ros_stamp_ns'] < sample['camera']['timestamp_unix_ns']
    assert sample['robot']['raw_after']['ros_stamp_ns'] > sample['camera']['timestamp_unix_ns']
    assert len((tmp_path/'pose.csv').read_text().splitlines()) == 1
    raw = np.loadtxt(str(tmp_path/'o_t_ee_raw.csv'), delimiter=',')
    np.testing.assert_allclose(matrix(raw), result['O_T_EE'])


def test_failed_image_write_does_not_commit_pose(tmp_path, monkeypatch):
    import cv2
    monkeypatch.setattr(cv2, 'imwrite', lambda *_: False)
    dataset = Dataset(tmp_path)
    try:
        with pytest.raises(RuntimeError, match='图像写入失败'):
            dataset.save(np.zeros((4, 4, 3), dtype=np.uint8), {}, match_pose(states(), EPOCH+362_500_000))
        assert dataset.count == 0
    finally:
        dataset.close()
    assert (tmp_path/'pose.csv').read_text() == ''
    assert (tmp_path/'samples.jsonl').read_text() == ''


def test_camera_only_data_has_no_fake_pose(tmp_path):
    dataset = Dataset(tmp_path)
    try:
        dataset.save(np.zeros((4, 4, 3), dtype=np.uint8), {}, None)
    finally:
        dataset.close()
    sample = json.loads((tmp_path/'samples/000000.json').read_text())
    assert sample['robot'] is None
    assert sample['usable_for_robot_calibration'] is False
    assert (tmp_path/'pose.csv').read_text() == ''


@pytest.mark.parametrize('visible,autosize,closed', [
    (-1, 0, False),  # This machine: GTK3, WINDOW_NORMAL, unsupported VISIBLE.
    (-1, 1, False),  # GTK3, WINDOW_AUTOSIZE.
    (1, 0, False),  # Backends supporting VISIBLE.
    (0, 0, True),
    (-1, -1, True),
])
def test_preview_visibility_backend_compatibility(visible, autosize, closed):
    import cv2
    from types import SimpleNamespace
    backend = SimpleNamespace(error=cv2.error, WND_PROP_VISIBLE=cv2.WND_PROP_VISIBLE,
                              WND_PROP_AUTOSIZE=cv2.WND_PROP_AUTOSIZE,
                              getWindowProperty=lambda name, prop: visible if prop == cv2.WND_PROP_VISIBLE else autosize)
    assert preview_closed(backend, 'preview') is closed


def test_destroyed_gtk_window_is_closed():
    import cv2
    from types import SimpleNamespace
    def query(name, prop):
        if prop == cv2.WND_PROP_VISIBLE:
            return -1
        raise cv2.error('NULL window')
    backend = SimpleNamespace(error=cv2.error, WND_PROP_VISIBLE=cv2.WND_PROP_VISIBLE,
                              WND_PROP_AUTOSIZE=cv2.WND_PROP_AUTOSIZE, getWindowProperty=query)
    assert preview_closed(backend, 'preview') is True
