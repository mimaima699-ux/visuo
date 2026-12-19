import numpy as np
import pytest
import trimesh

from adaptive_touch import (AdaptiveExplorer, CADSurface, ExplorerConfig, ParallelJawProbe,
                            PoseBelief, moved, tactile_initial_hypotheses)
from tactile_small_step import SmallStepBounds
from test_adaptive_touch import observation


def test_draft_reports_all_missing_mount_fields_without_promoting_it(tmp_path):
    import json
    from adaptive_small_step_worker import load_small_step_geometry, small_step_geometry_gaps
    from tactile_pose import geometry_template
    path = tmp_path/'draft.json'
    original = json.dumps(geometry_template())
    path.write_text(original)
    gaps = small_step_geometry_gaps(path)
    assert len(gaps) == 9
    assert all(any(key in gap and '安装变换' in gap for gap in gaps) for key in ('13', '17'))
    with pytest.raises(ValueError, match='自主连续流程暂不能启动'):
        load_small_step_geometry(path)
    assert path.read_text() == original


def test_adaptive_loop_redecides_after_every_capture_and_unload_then_stops():
    from tactile_small_step import execute_small_step_sites
    calls = []
    def capture(site):
        calls.append(('capture', site['index']))
        return dict(stop_confirmed=True)
    def decide(site):
        calls.append(('decide', site['index']))
        if site['index'] == 2:
            return dict(action='stop', complete=False, reason='contact_coverage_stalled')
        target = moved(np.eye(4), [(.0005, .001)[site['index']], 0, 0], [0, 0, 0])
        return dict(action='release_move_recontact', target_hand_pose_base=target.tolist())
    def move(site):
        calls.append(('move', site['index']))
        return dict(completed=True, controller_stop_confirmed=True)
    result = execute_small_step_sites(dict(O_T_EE=np.eye(4)), capture,
        lambda s:calls.append(('unload', s['index'])), decide, move, lambda *a,**kw:None)
    assert calls == [('capture', 0), ('unload', 0), ('decide', 0), ('move', 1),
                     ('capture', 1), ('unload', 1), ('decide', 1), ('move', 2),
                     ('capture', 2), ('unload', 2), ('decide', 2)]
    assert not result['completed'] and result['final_gripper_released']
    assert not result['full_object_pose_available']


@pytest.mark.parametrize('fault', ['capture', 'unload', 'decision', 'move', 'stop'])
def test_adaptive_loop_never_recontacts_after_a_fault(fault):
    from tactile_small_step import execute_small_step_sites
    count = [0]
    def capture(site):
        count[0] += 1
        return dict(stop_confirmed=fault != 'capture')
    def unload(site):
        if fault == 'unload':
            raise RuntimeError('still loaded')
    def decide(site):
        if fault == 'decision':
            raise RuntimeError('planner missing')
        return dict(action='release_move_recontact',
                    target_hand_pose_base=moved(np.eye(4), [.0005, 0, 0], [0, 0, 0]).tolist())
    with pytest.raises(RuntimeError):
        execute_small_step_sites(dict(O_T_EE=np.eye(4)), capture, unload, decide,
            lambda s:dict(completed=fault != 'move', controller_stop_confirmed=fault != 'stop'),
            lambda *a,**kw:None)
    assert count[0] == 1


def test_decision_wait_checks_live_guard_and_ignores_previous_request(tmp_path):
    import json
    from tactile_small_step import request_small_step_decision
    from test_close_patch import Clock
    clock = Clock()
    response = tmp_path/'response.json'
    response.write_text(json.dumps(dict(request_id=1, decision=dict(action='invalid'))))
    calls = []
    def guard():
        calls.append(clock())
        if len(calls) == 3:
            response.write_text(json.dumps(dict(request_id=2, decision=dict(action='stop'))))
    result = request_small_step_decision(tmp_path, dict(index=2), {}, guard,
                                        clock=clock, pause=clock.sleep)
    assert result == dict(action='stop') and len(calls) == 3
    assert json.loads((tmp_path/'request.json').read_text())['site_index'] == 2
    with pytest.raises(RuntimeError, match='loaded'):
        request_small_step_decision(tmp_path, dict(index=3), {},
            lambda:(_ for _ in ()).throw(RuntimeError('loaded')), clock=clock, pause=clock.sleep)


def test_planner_ray_model_uses_measured_mount_and_rejects_invalid_rays(tmp_path):
    from adaptive_small_step_worker import probe_from_geometry, pad_plane_axes, MountedPadProbe
    from test_tactile import calibrated_geometry, robot
    geometry, kin = calibrated_geometry(tmp_path)
    state = robot()
    for key, side in [('13', -1), ('17', 1)]:
        geometry['modules'][key].update(taxel_order_verified=True, inward_normal_sensor=[0., side, 0.])
    probe = probe_from_geometry(geometry, kin, state)
    surface = CADSurface(trimesh.creation.box(extents=[.03, .05, .04]))
    obj = moved(np.eye(4), [.01, 0, .1], [0, 0, 0])
    reading = probe.predict(surface, obj, np.eye(4))
    assert reading['contact'] and len(reading['points'])
    assert np.max(np.abs(reading['points'][:, 1])) == pytest.approx(.025)
    axes = pad_plane_axes(probe, np.eye(4))
    np.testing.assert_allclose(axes @ np.array([0, 1, 0]), 0.)
    with pytest.raises(ValueError, match='单位方向'):
        MountedPadProbe([[0, 0, 0]], [[0, 2, 0]], .01)
    geometry['modules']['13']['taxel_order_verified'] = False
    with pytest.raises(ValueError, match='编号'):
        probe_from_geometry(geometry, kin, state)


def test_real_session_reader_never_substitutes_predicted_points(tmp_path):
    import json
    from adaptive_small_step_worker import session_observation
    from test_tactile import calibrated_geometry, packet, robot
    geometry, kin = calibrated_geometry(tmp_path)
    folder = tmp_path/'sites/00'
    folder.mkdir(parents=True)
    state = robot()
    (folder/'summary.json').write_text(json.dumps(dict(stop_confirmed=True)))
    (folder/'plan.json').write_text(json.dumps(dict(initial_robot=state)))
    row = dict(type='press_sample', accepted=True, robot=state, tactile=packet(force=.4))
    from close_patch_policy import safety_config
    row['tactile'].update(patch_safety_enabled=True, patch_safety_limits=safety_config(), patch_safety_event=None)
    (folder/'events.jsonl').write_text(json.dumps(row)+'\n'+json.dumps(row)+'\n')
    observed, _ = session_observation(tmp_path, 0, geometry, kin)
    assert observed['points_base_m'] == pytest.approx(np.array([[.011, .032, .103]]))
    row['robot']['arm_received_monotonic_s'] = 95.
    (folder/'events.jsonl').write_text(json.dumps(row)+'\n')
    with pytest.raises(ValueError, match='不同步'):
        session_observation(tmp_path, 0, geometry, kin)


def test_worker_handles_a_real_format_contact_session_without_visual_input(tmp_path):
    import json
    from adaptive_small_step_worker import SmallStepWorker
    from test_tactile import calibrated_geometry, packet, robot
    from close_patch_policy import safety_config
    geometry, _ = calibrated_geometry(tmp_path)
    for key, side in [('13', -1), ('17', 1)]:
        geometry['modules'][key].update(taxel_order_verified=True, inward_normal_sensor=[0., side, 0.])
    geometry_path = tmp_path/'calibrated.json'
    geometry_path.write_text(json.dumps(geometry))
    mesh_path = tmp_path/'test_box.obj'
    trimesh.creation.box(extents=[30, 50, 40]).export(mesh_path)
    control = tmp_path/'control'
    site = control/'sites/00'
    site.mkdir(parents=True)
    state = robot()
    tactile = packet(force=.4)
    tactile.update(patch_safety_enabled=True, patch_safety_limits=safety_config(), patch_safety_event=None)
    (site/'summary.json').write_text(json.dumps(dict(stop_confirmed=True)))
    (site/'plan.json').write_text(json.dumps(dict(initial_robot=state)))
    (site/'events.jsonl').write_text(json.dumps(dict(type='press_sample', accepted=True,
        robot=state, tactile=tactile))+'\n')
    worker = SmallStepWorker(control, geometry_path, mesh_path)
    result = worker.decide(dict(site_index=0, robot=state))
    assert result['action'] in ('release_move_recontact', 'stop')
    saved = json.loads((control/'adaptive_state.json').read_text())
    assert saved['visual_used'] is False and not saved['environment_collision_checked']
    assert len(saved['contact_points_base_m']) == 1
    assert len(worker.belief.poses) == 24
    assert not saved['state']['full_object_pose_available']
    count = len(worker.belief.sites)
    worker.decide(dict(site_index=0, robot=state))
    assert len(worker.belief.sites) == count


def test_small_steps_can_pass_old_one_mm_boundary_without_resetting_global_origin():
    b = SmallStepBounds()
    origin = np.eye(4)
    current = origin.copy()
    for value in (.0005, .001, .0015, .002, .0025, .003):
        target = moved(origin, [value, 0, 0], [0, 0, 0])
        b.check(current, target, origin)
        current = target
    with pytest.raises(RuntimeError, match='固定原点'):
        b.check(current, moved(origin, [.0035, 0, 0], [0, 0, 0]), origin)


def test_small_step_guards_reject_long_step_rotation_and_measured_escape():
    b = SmallStepBounds()
    with pytest.raises(RuntimeError, match='单步'):
        b.check(np.eye(4), moved(np.eye(4), [.0011, 0, 0], [0, 0, 0]), np.eye(4))
    with pytest.raises(RuntimeError, match='姿态'):
        b.check(np.eye(4), moved(np.eye(4), [0, 0, 0], [0, 0, .01]), np.eye(4))
    with pytest.raises(RuntimeError, match='实测'):
        b.guard_measured(moved(np.eye(4), [.0014, 0, 0], [0, 0, 0]), np.eye(4), np.eye(4))
    with pytest.raises(ValueError):
        SmallStepBounds(radius_from_origin_m=.01)


def test_pure_tactile_bootstrap_has_multiple_hypotheses_and_uses_no_visual_pose():
    surface = CADSurface(trimesh.creation.box(extents=[.03, .02, .04]))
    contacts = np.array([[x, .01, z] for x in [-.01, 0, .01] for z in [-.015, 0, .015]])
    seeds = tactile_initial_hypotheses(surface, contacts, np.eye(4))
    assert len(seeds['poses']) == 24 and not seeds['visual_used']
    assert not seeds['unique_pose_claimed']
    assert len({tuple(np.round(np.asarray(p)[:3, :3].ravel(), 5)) for p in seeds['poses']}) == 24
    with pytest.raises(ValueError, match='触点'):
        tactile_initial_hypotheses(surface, [], np.eye(4))


def test_small_step_incremental_fit_reduces_exact_residual_without_discarding_ambiguity():
    surface = CADSurface(trimesh.creation.box(extents=[.03, .02, .04]))
    seeds = [moved(np.eye(4), [0, d, 0], [0, 0, 0]) for d in [.001, -.001]]
    b = PoseBelief(surface, seeds, ExplorerConfig.small_translation())
    points = np.array([[x, .01, z] for x in [-.01, 0, .01] for z in [-.015, 0, .015]])
    before = [np.mean(surface.nearest(points, p)[1]) for p in seeds]
    state = b.observe(observation(points))
    after = [np.mean(surface.nearest(points, p)[1]) for p in b.poses]
    assert all(a < old*.1 for a, old in zip(after, before))
    assert len(b.poses) == 2 and state['local_constraint_rank'] == 3
    assert not state['complete']


def test_small_adaptive_planner_selects_an_allowed_step_and_does_not_propose_rotations():
    surface = CADSurface(trimesh.creation.box(extents=[.03, .02, .04]))
    belief = PoseBelief(surface, [np.eye(4)], ExplorerConfig.small_translation())
    x, z = np.meshgrid(np.linspace(-.014, .014, 7), np.linspace(-.019, .019, 9))
    probe = ParallelJawProbe(np.column_stack((x.ravel(), z.ravel())))
    belief.observe(observation(probe.predict(surface, np.eye(4), np.eye(4))['points']))
    explorer = AdaptiveExplorer(belief, probe, np.eye(4), lambda *_:True,
                                translation_axes_base=[[1., 0, 0], [0, 0, 1.]])
    action = explorer.propose(np.eye(4))
    assert action['action'] == 'release_move_recontact'
    target = np.asarray(action['target_hand_pose_base'])
    SmallStepBounds().check(np.eye(4), target, np.eye(4))
    assert target[1, 3] == pytest.approx(0.)
    assert .00049 <= np.linalg.norm(target[:3, 3]) <= .00101
