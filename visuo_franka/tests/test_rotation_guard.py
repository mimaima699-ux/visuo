"""Regression for rounded Franka tool transforms; no ROS/hardware access."""
import copy

import numpy as np
import pytest

from tactile_scan_policy import ScanPoseError, require_site_pose
from tactile_small_step import SmallStepBounds
from trajectory import rotation_distance, transform
from test_tactile import robot


def recorded_pose():
    # O_T_EE from tactile_scan_20261215_144458_35593/control/plan.json.
    # F_T_EE has 0.707099974 on the +/-45deg entries, det=0.9999807469.
    pose = np.eye(4)
    pose[:3, :3] = [[.016223735479330523, .9993676642616612, .03133413218400288],
                   [.9981597843722931, -.01436211035946893, -.05875021704515103],
                   [-.05826304291883337, .032229618604971075, -.9977808297203464]]
    return pose


def rotate(pose, angle):
    c, s = np.cos(angle), np.sin(angle)
    result = pose.copy()
    result[:3, :3] = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ pose[:3, :3]
    return result


def test_identical_recorded_pose_has_zero_angle_without_changing_raw_feedback():
    pose = recorded_pose()
    original = pose.copy()
    transform(pose)  # Same validity tolerance as before the fix.
    raw = np.arccos(np.clip((np.trace(pose[:3, :3].T @ pose[:3, :3])-1)/2, -1., 1.))
    assert raw == pytest.approx(.006205346174510712)
    assert rotation_distance(pose, pose) < 1e-14
    np.testing.assert_array_equal(pose, original)


@pytest.mark.parametrize('angle', [1e-8, .0009, .0011, .009, .011, .034, .036, np.pi])
def test_small_and_large_actual_rotations_remain_visible_with_rounded_tool(angle):
    pose = recorded_pose()
    assert rotation_distance(pose, rotate(pose, angle)) == pytest.approx(angle, abs=1e-12)
    assert rotation_distance(rotate(pose, angle), pose) == pytest.approx(angle, abs=1e-12)


@pytest.mark.parametrize('invalid', ['scale', 'reflection', 'singular', 'nan', 'last_row'])
def test_projection_never_hides_invalid_transforms(invalid):
    pose = recorded_pose()
    if invalid == 'scale': pose[:3, :3] *= .99
    if invalid == 'reflection': pose[:3, 0] *= -1
    if invalid == 'singular': pose[:3, 0] = 0
    if invalid == 'nan': pose[0, 0] = np.nan
    if invalid == 'last_row': pose[3, 3] = 2
    with pytest.raises(ValueError): rotation_distance(pose, pose)


@pytest.mark.parametrize('angle', [0., .0009, .0011])
def test_site_and_small_step_guards_retain_original_rotation_limit(angle):
    state = robot()
    state['O_T_EE'] = recorded_pose().tolist()
    reference = copy.deepcopy(state)
    state['O_T_EE'] = rotate(recorded_pose(), angle).tolist()
    site = dict(index=0, position_base_m=[0., 0., 0.])
    if angle < .001:
        require_site_pose(state, reference, site)
        SmallStepBounds().check(reference['O_T_EE'], state['O_T_EE'], reference['O_T_EE'])
    else:
        with pytest.raises(ScanPoseError) as error: require_site_pose(state, reference, site)
        assert error.value.diagnostic['rotation_error_rad'] == pytest.approx(angle)
        assert error.value.diagnostic['max_rotation_error_rad'] == .001
        with pytest.raises(RuntimeError, match='固定姿态'):
            SmallStepBounds().check(reference['O_T_EE'], state['O_T_EE'], reference['O_T_EE'])


@pytest.mark.parametrize('change', ['position', 'tool'])
def test_site_guard_still_rejects_translation_or_tool_change(change):
    reference = robot()
    state = copy.deepcopy(reference)
    if change == 'position': state['O_T_EE'][0][3] = .00031
    if change == 'tool': state['F_T_EE'][2][3] = .001
    with pytest.raises(ScanPoseError):
        require_site_pose(state, reference, dict(index=0, position_base_m=[0., 0., 0.]))
