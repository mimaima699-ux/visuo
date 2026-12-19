"""Offline multi-site integration: real close/release policies, simulated IO.

The decision callback supplies bounded targets; separate worker tests exercise
CAD decisions. This does not validate physical release, arm motion or 6D pose.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import close_until_patch
from close_patch_policy import PressureTargetLatch
from relative_unload import RelativeUnload
from tactile_scan_policy import wait_unloaded
from tactile_small_step import execute_small_step_sites
from test_close_patch import setup
from test_relative_unload import released


@pytest.mark.parametrize('release_fault', [False, True])
@pytest.mark.parametrize('target_mode', ['pressure', 'bilateral_pressure', 'bilateral_contact'])
def test_three_press_cycles_with_new_ports_relative_release_and_old_target_latch(
        tmp_path, monkeypatch, release_fault, target_mode):
    bilateral_pressure = target_mode == 'bilateral_pressure'
    bilateral_contact = target_mode == 'bilateral_contact'
    monitor, actions, clock = setup(tmp_path, monkeypatch, 'none')
    latch = PressureTargetLatch(bilateral=bilateral_pressure, contact=bilateral_contact)
    base_read = close_until_patch.read_tactile
    phase = dict(loading=False, target_seen=False, site=0)
    order, targets, captures = [], [], []
    release_guard = [None]
    source_cache = dict(stamp=None, sequence=0, packet=None)

    def source(*args, **kwargs):
        from test_close_patch import packet
        template = base_read(*args, **kwargs)
        seq, stamp = template['sequence'], template['sample_finished_monotonic_s']
        if bilateral_contact:
            # Like the real collector: one immutable sample per acquisition,
            # not a changed force payload under the previous sequence number.
            if source_cache['stamp'] == stamp:
                return source_cache['packet']
            source_cache['stamp'] = stamp
            source_cache['sequence'] += 1
            seq = source_cache['sequence']
        if phase['loading'] and actions.goals:
            force = .4
            if len(actions.goals) >= 4 and not phase['target_seen']:
                force = 1.1 if bilateral_pressure else 1.
                phase['target_seen'] = True
            value = packet(seq, stamp, (1, 1), force)
        else:
            # Absolute contact detector stays true after release: the relative
            # path must carry the sequence through planning and arm transfer.
            value = released(seq, stamp, normal=.1, resultant=-.4)
        value['module_binding'] = {'13': 5, '17': 9}
        for key, physical in value['module_binding'].items():
            value['modules'][key]['source_module_id'] = physical
        result = latch.update(value)
        source_cache['packet'] = result
        return result

    monkeypatch.setattr(close_until_patch, 'read_tactile', source)

    def capture(site):
        order.append(('capture', site['index']))
        phase.update(loading=True, target_seen=False, site=site['index'])
        actions.goals.clear()
        release_guard[0] = None
        clock.sleep(.02)
        result = close_until_patch.run(monitor, actions, Path('simulated'),
            tmp_path/str(site['index']), tmp_path/'robot.json', clock=clock,
            pause=clock.sleep, continuous=True, press_to_force=not bilateral_contact,
            bilateral_pressure=bilateral_pressure, bilateral_contact=bilateral_contact)
        assert len(actions.goals) == (1 if bilateral_contact else 4)  # No previous-site latch reuse.
        assert result['pressure_target_reached'] and result['stop_confirmed']
        targets.append(result['pressure_target_event']['sequence'])
        captures.append(result)
        return result

    def unload(site):
        order.append(('unload', site['index']))
        rows = [json.loads(line) for line in (tmp_path/str(site['index'])/'events.jsonl').read_text().splitlines()]
        loading = [(row['tactile'], row['robot']) for row in rows
                   if row['type'] == 'press_sample' and row.get('accepted')]
        check = RelativeUnload(loading, monitor.snapshot(), 'test')
        phase['loading'] = False
        monitor.width += .001 if release_fault else .005
        started = clock()
        clock.sleep(.02)
        report = wait_unloaded(source, monitor.snapshot, 'test', lambda **row: None,
            after=started, clock=clock, pause=clock.sleep, relative=check)
        assert report['mode'] == 'relative'
        release_guard[0] = check

    def decide(site):
        order.append(('decide', site['index']))
        release_guard[0].require(source(), clock())
        if site['index'] == 2:
            return dict(action='stop', complete=False, reason='contact_coverage_stalled')
        target = np.eye(4)
        target[0, 3] = (site['index']+1)*.0005
        return dict(action='release_move_recontact', target_hand_pose_base=target.tolist())

    def move(site):
        order.append(('move', site['index']))
        release_guard[0].require(source(), clock())
        return dict(completed=True, controller_stop_confirmed=True)

    def run():
        return execute_small_step_sites(monitor.snapshot(), capture, unload, decide,
                                       move, lambda *a, **kw: None)

    if release_fault:
        with pytest.raises(RuntimeError, match='卸载未确认'):
            run()
        assert order == [('capture', 0), ('unload', 0)]
    else:
        result = run()
        assert order == [('capture', 0), ('unload', 0), ('decide', 0), ('move', 1),
                         ('capture', 1), ('unload', 1), ('decide', 1), ('move', 2),
                         ('capture', 2), ('unload', 2), ('decide', 2)]
        assert len(captures) == 3 and targets[0] < targets[1] < targets[2]
        assert result['final_gripper_released'] and not result['full_object_pose_available']
