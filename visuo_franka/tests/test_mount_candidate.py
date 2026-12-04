import copy

import numpy as np
import pytest

from build_mount_candidate import place, replay, sensor_transform, write_urdf


def fixture():
    points = np.zeros((135, 3))
    points[:, 0] = np.linspace(-.012, .012, 135)
    points[:, 1] = np.linspace(0, .028, 135)
    points[:, 2] = .00415
    model = {'modules': {}}
    for key, side, finger in [('13', 1, 0), ('17', -1, 1)]:
        model['modules'][key] = dict(side=side, finger_index=finger,
            finger_from_sensor_candidate=sensor_transform(points, side, .00685).tolist(),
            taxel_positions_m=points.tolist())
    row = dict(type='sample', session_id='one', sequence=1,
               sample_started_monotonic_s=10., sample_finished_monotonic_s=10.2,
               robot=dict(arm_received_monotonic_s=10.1, gripper_received_monotonic_s=10.1,
                          dq_rad_s=[0.]*7, finger_positions_m=[.02, .02],
                          O_T_EE=np.eye(4).tolist(), F_T_EE=np.eye(4).tolist()),
               detection={key:dict(contact=True, active_taxel_indices=[0],
                                   positive_normal_delta_n=[.4]*135, on_threshold_n=.3)
                          for key in ('13', '17')})
    return points, model, row


def test_inward_normals_gap_and_rigid_distances():
    points, model, _ = fixture()
    for key, module in model['modules'].items():
        transform = np.asarray(module['finger_from_sensor_candidate'])
        assert np.linalg.det(transform[:3, :3]) == pytest.approx(1)
        assert transform[1, 2] == -module['side']
        placed = place(points, module['side'], .02, transform, np.eye(4))
        assert np.linalg.norm(placed[-1]-placed[0]) == pytest.approx(np.linalg.norm(points[-1]-points[0]))
    left = place(points[:1], 1, .02, model['modules']['13']['finger_from_sensor_candidate'], np.eye(4))
    right = place(points[:1], -1, .02, model['modules']['17']['finger_from_sensor_candidate'], np.eye(4))
    assert left[0, 1]-right[0, 1] == pytest.approx(.04-.0137)
    assert left[0, 2] == pytest.approx(.0584+.063)


def test_replay_uses_each_samples_width_pose_and_deduplicates_frames():
    _, model, first = fixture()
    second = copy.deepcopy(first)
    second['sequence'] = 2
    second['robot']['finger_positions_m'] = [.025, .025]
    second['robot']['O_T_EE'][2][3] = .01
    records, distinct, rejected = replay([first, first, second], model)
    assert len(records) == 4 and len(distinct) == 2 and not rejected
    a, b = np.array(records[0]['point_base_m_candidate']), np.array(records[2]['point_base_m_candidate'])
    assert np.linalg.norm((b-a)[:2]) == pytest.approx(.005)
    assert b[2]-a[2] == pytest.approx(.01)


def test_urdf_matches_numeric_chain_and_candidate_is_rejected_by_runtime(tmp_path):
    import json
    from visuo.kinematics import URDFKinematics
    from tactile_pose import load_geometry

    points, model, _ = fixture()
    path = tmp_path/'candidate.urdf'
    write_urdf(path, model)
    poses = URDFKinematics(path, 'hand').forward({'finger_joint13':.02, 'finger_joint17':.02})
    for key, module in model['modules'].items():
        transformed = points @ poses['sensor'+key][:3, :3].T + poses['sensor'+key][:3, 3]
        numeric = place(points, module['side'], .02, module['finger_from_sensor_candidate'], np.eye(4))
        np.testing.assert_allclose(transformed, numeric, atol=1e-12)
    candidate = tmp_path/'candidate.json'
    candidate.write_text(json.dumps(dict(schema='paxini-offline-mount-candidate-v1', calibrated=False)))
    with pytest.raises(ValueError, match='缺少已验证'):
        load_geometry(candidate)


@pytest.mark.parametrize('fault', ['stale', 'motion', 'index', 'reflection', 'weak'])
def test_invalid_data_not_exported(fault):
    _, model, row = fixture()
    if fault == 'stale': row['robot']['arm_received_monotonic_s'] = 8
    if fault == 'motion': row['robot']['dq_rad_s'][0] = .2
    if fault == 'index': row['detection']['13']['active_taxel_indices'] = [-1]
    if fault == 'reflection': row['robot']['O_T_EE'][0][0] = -1
    if fault == 'weak':
        for value in row['detection'].values(): value['positive_normal_delta_n'] = [.1]*135
    records, _, rejected = replay([row], model)
    assert records == []
    assert bool(rejected) == (fault != 'weak')
