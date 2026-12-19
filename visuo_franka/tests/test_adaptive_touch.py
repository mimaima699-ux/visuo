"""Adaptive action decisions and closed-loop failure semantics, no hardware."""
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from adaptive_touch import (AdaptiveExplorer, CADSurface, ExplorerConfig,
                            ParallelJawProbe, PoseBelief, moved, run_closed_loop, deployment_gaps)


def components(config=None):
    surface = CADSurface(trimesh.creation.box(extents=[.03, .02, .04]))
    cfg = config or ExplorerConfig()
    belief = PoseBelief(surface, [np.eye(4)], cfg)
    x, z = np.meshgrid(np.linspace(-.016, .016, 5), np.linspace(-.021, .021, 7))
    probe = ParallelJawProbe(np.column_stack((x.ravel(), z.ravel())))
    return belief, probe


def observation(points, hand=None, **extra):
    return dict(points_base_m=np.asarray(points).reshape(-1, 3).tolist(),
                geometry_verified=True, fixed_object=True, synchronized=True,
                stop_confirmed=True, hand_pose_base=np.eye(4).tolist() if hand is None else hand.tolist(), **extra)


def test_real_geometry_or_synchronization_missing_blocks_estimation():
    for key in ('geometry_verified', 'fixed_object', 'synchronized'):
        b, _ = components()
        sample = observation([[0, .01, 0]])
        sample[key] = False
        with pytest.raises(ValueError):
            b.observe(sample)
        assert not b.points


def test_unconfigured_geometry_cannot_be_reported_ready_for_autonomous_motion(tmp_path):
    import json
    from tactile_pose import geometry_template
    geometry = geometry_template()
    path = tmp_path/'draft.json'
    path.write_text(json.dumps(geometry))
    gaps = deployment_gaps(geometry, {}, dict(supports_rotation=False))
    assert 'sensor_mount_and_taxel_geometry_not_verified' in gaps
    assert 'arm_adapter_cannot_execute_viewpoint_rotations' in gaps
    assert 'real_fixture_and_gripper_swept_collision_check_missing' in gaps
    assert any('serial_to_vendor_index' in s for s in gaps)
    from adaptive_touch_review import review
    report = review(tmp_path, path, fixed_object=True)
    assert report['status'] == 'needs_verified_sensor_geometry'
    assert report['recorded_contact_observation_count'] == 0
    assert not report['real_execution_ready'] and not report['full_object_pose_available']


def test_many_repeated_plane_contacts_do_not_mean_pose_success():
    b, _ = components()
    x, z = np.meshgrid(np.linspace(-.01, .01, 5), np.linspace(-.015, .015, 6))
    pts = np.column_stack((x.ravel(), np.full(x.size, .01), z.ravel()))
    for i in range(4):
        b.observe(observation(pts, moved(np.eye(4), [i*.002, 0, 0], [0, 0, 0])))
    state = b.assess()
    assert state['local_constraint_rank'] == 3
    assert not state['complete'] and not state['full_object_pose_available']
    assert state['point_count'] == len(pts)


def test_spherical_symmetry_not_resolved_by_large_cloud():
    b, _ = components()
    b.surface = CADSurface(trimesh.creation.icosphere(subdivisions=2, radius=.02))
    # Points in triangle interiors have radial face normals; the rotational
    # Jacobian about the centre vanishes even with full surface coverage.
    pts = b.surface.mesh.triangles_center
    b.points = list(pts)
    state = b.assess()
    assert state['local_constraint_rank'] <= 3
    assert not state['complete']


def test_budget_and_empty_stop_never_report_pose_success():
    b, _ = components(ExplorerConfig(max_empty_sites=2))
    b.observe(observation([]))
    b.observe(observation([]))
    s = b.assess()
    assert s['should_stop'] and s['reason'] == 'insufficient_new_contacts'
    assert not s['complete']


def test_duplicate_contact_rounds_do_not_improve_confidence_or_count_as_new_coverage():
    b, _ = components(ExplorerConfig(max_empty_sites=2))
    for i in range(3):
        b.observe(observation([[0, .01, 0]], moved(np.eye(4), [i*.002, 0, 0], [0, 0, 0])))
    state = b.assess()
    assert state['reason'] == 'contact_coverage_stalled'
    assert not state['complete'] and state['stable_updates'] == 0
    assert state['point_count'] == 1


def test_success_requires_precision_agreement_and_several_new_stable_observations():
    b, _ = components(ExplorerConfig(max_sites=8))
    rounds = []
    for site in range(4):
        points = []
        for axis in range(3):
            rest = [i for i in range(3) if i != axis]
            for sign in (-1, 1):
                for x in (-.005, .005):
                    point = np.zeros(3)
                    point[axis] = sign*[.015, .01, .02][axis]
                    point[rest] = [x+site*.0004, -.004+site*.002]
                    points.append(point)
        rounds.append(observation(points, moved(np.eye(4), [site*.002, 0, 0], [0, 0, 0])))
    states = [b.observe(r) for r in rounds]
    assert not any(s['complete'] for s in states[:-1])
    assert states[-1]['complete'] and states[-1]['reason'] == 'pose_precision_reached'
    assert states[-1]['local_constraint_rank'] == 6


def test_predicted_points_do_not_enter_measured_cloud_and_collision_filters_targets():
    b, p = components()
    e = AdaptiveExplorer(b, p, np.eye(4), lambda start, end:end[0, 3] > .001)
    action = e.propose(np.eye(4))
    assert action['action'] == 'release_move_recontact'
    assert action['target_hand_pose_base'][0][3] > .001
    assert not b.points and not b.sites
    assert action['predicted_points_are_measurements'] is False


def test_blocked_workspace_stops_without_fabricating_pose():
    b, p = components()
    e = AdaptiveExplorer(b, p, np.eye(4), lambda *_:False)
    d = e.propose(np.eye(4))
    assert d['action'] == 'stop' and not d['full_object_pose_available']


def test_next_action_changes_when_different_contact_geometry_is_observed():
    b1, p = components()
    b2, _ = components()
    def two_faces(axis):
        points = []
        rest = [i for i in range(3) if i != axis]
        for sign in (-1, 1):
            for a in (-.004, 0, .004):
                for c in (-.005, 0, .005):
                    point = np.zeros(3)
                    point[axis] = sign*[.015, .01, .02][axis]
                    point[rest] = [a, c]
                    points.append(point)
        return points
    # Already seeing X-normal faces should value Y-normal contact differently
    # from already seeing Y-normal faces. Both sets have the same point count.
    b1.observe(observation(two_faces(0)))
    b2.observe(observation(two_faces(1)))
    a1 = AdaptiveExplorer(b1, p, np.eye(4), lambda *_:True).propose(np.eye(4))
    a2 = AdaptiveExplorer(b2, p, np.eye(4), lambda *_:True).propose(np.eye(4))
    assert not np.allclose(a1['target_hand_pose_base'], a2['target_hand_pose_base'])
    for action in (a1, a2):
        assert action['decision_basis']['local_constraint_rank'] < 6
        assert action['ranked_alternatives'][0]['score'] == action['score']
        assert action['decision_basis']['weak_pose_directions_normalized']
        assert action['expected_new_contact_voxels'] > 0


def test_forecast_duplicate_points_cannot_fake_information_gain():
    b, _ = components(ExplorerConfig(allow_rotation=False))
    points = np.array([[0., .01, 0.], [.003, .01, .003]])
    b.observe(observation(points))
    class RepeatedContact:
        def predict(self, *args):
            return dict(points=np.repeat(points, 10, axis=0), contact=True, signature=[1., 1.])
    decision = AdaptiveExplorer(b, RepeatedContact(), np.eye(4), lambda *_:True).propose(np.eye(4))
    assert decision['action'] == 'stop'
    assert decision['reason'] == 'no_admissible_informative_action'
    assert not decision['full_object_pose_available']
    assert len(b.points) == 2


@pytest.mark.parametrize('fault', ['capture_stop', 'unload', 'move_stop'])
def test_closed_loop_never_moves_after_unconfirmed_stop_or_release(fault):
    b, p = components()
    e = AdaptiveExplorer(b, p, np.eye(4), lambda *_:True)
    calls = []
    def capture(hand):
        calls.append('capture')
        sample = observation([], hand)
        sample['stop_confirmed'] = fault != 'capture_stop'
        return sample
    def release():
        calls.append('release')
        return dict(unloaded=fault != 'unload', stop_confirmed=True)
    def move(*_):
        calls.append('move')
        return dict(completed=True, stop_confirmed=False)
    with pytest.raises(RuntimeError):
        run_closed_loop(e, capture, release, move, lambda *_a, **_k:None)
    assert calls.count('capture') == 1
    assert ('move' in calls) == (fault == 'move_stop')


def test_ideal_probe_reports_contact_only_where_actual_cad_rays_hit():
    b, p = components()
    near = p.predict(b.surface, np.eye(4), np.eye(4))
    far = p.predict(b.surface, moved(np.eye(4), [1., 0, 0], [0, 0, 0]), np.eye(4))
    assert near['contact'] and near['width_m'] == pytest.approx(.02)
    assert not far['contact'] and len(far['points']) == 0
    assert np.max(np.abs(near['points'][:, 1])) == pytest.approx(.01)
