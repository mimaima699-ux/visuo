"""Weaker-pad target, independent strong-pad limits and real closure wiring."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

import close_until_patch as runner
from close_patch_policy import (PressureTargetLatch, checked_packet, checked_pressure_target,
                                current_pressure_target, pressure_stop_reason)
from test_close_patch import packet, setup


def two_peaks(seq=1, stamp=100., peaks=(0., 0.)):
    value = packet(seq, stamp)
    for key, force in zip(('13', '17'), peaks):
        side = packet(seq, stamp, (1, 1), force=force)
        value['modules'][key] = side['modules'][key]
        value['detection'][key] = side['detection'][key]
    return value


@pytest.mark.parametrize('peaks', [(0., 1.), (0., 1.1), (1.1, 0.), (.9, 1.1), (1.1, 1.)])
def test_one_pad_or_weaker_pad_below_target_does_not_stop(peaks):
    value = PressureTargetLatch(bilateral=True).update(two_peaks(peaks=peaks))
    checked_pressure_target(value, bilateral=True)
    assert current_pressure_target(value, bilateral=True) is None
    assert pressure_stop_reason(value, 1, bilateral=True) is None


def test_requires_same_frame_bilateral_target_and_uses_weaker_pad():
    latch = PressureTargetLatch(bilateral=True)
    latch.update(two_peaks(1, 100., (1.1, 0.)))
    second = latch.update(two_peaks(2, 100.1, (0., 1.1)))
    assert pressure_stop_reason(second, 1, bilateral=True) is None
    hit = latch.update(two_peaks(3, 100.2, (1.15, 1.1)))
    checked_pressure_target(hit, bilateral=True)
    assert hit['pressure_target_event']['module_id'] == '17'
    assert hit['pressure_target_event']['normal_delta_n'] == 1.1
    assert pressure_stop_reason(hit, 1, bilateral=True) == 'bilateral_force_target'
    after = latch.update(two_peaks(4, 100.3))
    assert pressure_stop_reason(after, 1, bilateral=True) == 'bilateral_force_target'
    assert pressure_stop_reason(after, 4, bilateral=True) is None


@pytest.mark.parametrize('kind', ['taxel', 'resultant', 'sum'])
def test_brief_strong_pad_limit_latches_without_weak_pad_and_expires_at_next_site(kind):
    latch = PressureTargetLatch(bilateral=True)
    peak = two_peaks(1, 100., (0., 1.2 if kind == 'taxel' else .3))
    if kind == 'resultant':
        peak['detection']['17']['resultant_delta_n'] = [2.4, 0., 0.]
    if kind == 'sum':
        peak['detection']['17']['positive_normal_delta_n'] = [.3]*16+[0.]*119
    hit = latch.update(peak)
    checked_pressure_target(hit, bilateral=True)
    assert hit['pressure_target_event'] is None
    after = latch.update(two_peaks(2, 100.1))
    checked_pressure_target(after, bilateral=True)
    assert pressure_stop_reason(after, 1, bilateral=True) == 'pressure_target_17'
    assert pressure_stop_reason(after, 2, bilateral=True) is None
    next_hit = latch.update(two_peaks(3, 100.2, (1.2, 0.)))
    assert pressure_stop_reason(next_hit, 2, bilateral=True) == 'pressure_target_13'


@pytest.mark.parametrize('change', ['mode', 'missing_limit', 'limit_session', 'limit_future',
                                   'limit_nan', 'limit_evidence', 'limit_below', 'target_peaks',
                                   'target_weak_side'])
def test_inconsistent_or_corrupt_bilateral_evidence_is_rejected(change):
    latch = PressureTargetLatch(bilateral=True)
    latch.update(two_peaks(1, 99.9, (0., 1.2)))
    value = copy.deepcopy(latch.update(two_peaks(2, 100., (1.15, 1.1))))
    if change == 'mode': value['pressure_target_config'] = PressureTargetLatch().update(packet())['pressure_target_config']
    if change == 'missing_limit': value.pop('pressure_limit_event')
    if change == 'limit_session': value['pressure_limit_event']['session_id'] = 'other'
    if change == 'limit_future': value['pressure_limit_event']['sequence'] = 3
    if change == 'limit_nan': value['pressure_limit_event']['sample_finished_monotonic_s'] = float('nan')
    if change == 'limit_evidence': value['pressure_limit_event'].pop('metrics')
    if change == 'limit_below': value['pressure_limit_event']['metrics']['17']['taxel_max_n'] = .5
    if change == 'target_peaks': value['pressure_target_event']['per_side_peak_n']['13'] = 0.
    if change == 'target_weak_side': value['pressure_target_event']['module_id'] = '13'
    with pytest.raises(RuntimeError): checked_pressure_target(value, bilateral=True)


@pytest.mark.parametrize('outcome', ['bilateral_target', 'strong_limit', 'bound', 'no_progress', 'hard', 'stale'])
def test_real_closure_continues_single_side_but_never_ignores_strong_side_or_fault(tmp_path, monkeypatch, outcome):
    monitor, actions, clock = setup(tmp_path, monkeypatch,
                                     'no_progress' if outcome == 'no_progress' else 'none')
    latch = PressureTargetLatch(bilateral=True)
    spike_seen = []
    def read(*a, **kw):
        seq = int(round((clock()-100)*100))+1
        peaks = (0., 1.1) if actions.goals else (0., 0.)
        if len(actions.goals) >= 3 and not spike_seen:
            if outcome == 'bilateral_target': peaks = (1.1, 1.1)
            if outcome == 'strong_limit': peaks = (0., 1.2)
            if outcome == 'hard': peaks = (0., 1.5)
            if outcome == 'stale': raise RuntimeError('stale tactile')
            spike_seen.append(seq)
        return latch.update(two_peaks(seq, clock(), peaks))
    monkeypatch.setattr(runner, 'read_tactile', read)
    def run():
        return runner.run(monitor, actions, Path('fake'), tmp_path/'control', tmp_path/'robot.json',
                          clock=clock, pause=clock.sleep, continuous=True, press_to_force=True,
                          bilateral_pressure=True)
    if outcome in ('hard', 'stale'):
        with pytest.raises(RuntimeError): run()
        assert len(actions.goals) == 3 and actions.stops
        assert json.loads((tmp_path/'control/summary.json').read_text())['stop_confirmed']
        return
    result = run()
    assert result['stop_confirmed'] and not result['arm_commanded']
    assert result['first_contact_width_m']-result['final_width_m'] <= .003+1e-8
    assert min(actions.goals) >= .020
    if outcome == 'bilateral_target':
        assert len(actions.goals) == 3 and result['pressure_target_reached']
        assert result['pressure_stop_reason'] == 'bilateral_force_target'
    elif outcome == 'strong_limit':
        assert len(actions.goals) == 3 and result['pressure_limit_reached']
        assert not result['pressure_target_reached'] and not result['completed']
        assert result['pressure_stop_reason'] == 'pressure_target_17'
    else:
        assert not result['pressure_target_reached'] and not result['completed']
        if outcome == 'no_progress': assert len(actions.goals) == 1
        else: assert len(actions.goals) > 3


def test_complete_patch_below_bilateral_target_is_not_success(tmp_path, monkeypatch):
    monitor, actions, clock = setup(tmp_path, monkeypatch, 'none')
    latch = PressureTargetLatch(bilateral=True)
    def read(*a, **kw):
        seq = int(round((clock()-100)*100))+1
        return latch.update(two_peaks(seq, clock(), (.4, 1.1) if actions.goals else (0., 0.)))
    monkeypatch.setattr(runner, 'read_tactile', read)
    result = runner.run(monitor, actions, Path('fake'), tmp_path/'control', tmp_path/'robot.json',
                        clock=clock, pause=clock.sleep, continuous=True, press_to_force=True,
                        bilateral_pressure=True)
    assert result['quality']['complete']
    assert not result['completed'] and not result['pressure_target_reached']
    assert result['reason'] == 'partial_patch_bilateral_target_not_reached'


@pytest.mark.parametrize('limit', [False, True])
def test_bilateral_capture_success_requires_target_not_just_enough_frames(tmp_path, monkeypatch, limit):
    monitor, actions, clock = setup(tmp_path, monkeypatch, 'none')
    latch = PressureTargetLatch(bilateral=True)
    def read(*a, **kw):
        seq = int(round((clock()-100)*100))+1
        peaks = (.4, 1.1) if actions.goals else (0., 0.)
        if len(actions.goals) >= 3: peaks = (.4, 1.2) if limit else (1.1, 1.1)
        return latch.update(two_peaks(seq, clock(), peaks))
    monkeypatch.setattr(runner, 'read_tactile', read)
    result = runner.run(monitor, actions, Path('fake'), tmp_path/'control', tmp_path/'robot.json',
                        clock=clock, pause=clock.sleep, continuous=True, press_to_force=True,
                        bilateral_pressure=True)
    assert len(actions.goals) == 3 and result['quality']['complete']
    assert result['completed'] is (not limit)
    assert result['pressure_target_reached'] is (not limit)
    assert result['pressure_limit_reached'] is limit
    if limit: assert result['reason'] == 'partial_patch_pressure_target_17'


def test_bilateral_collector_records_target_and_independent_limit_before_hard_overload(tmp_path, monkeypatch):
    import tactile_capture
    import visuo.paxini_gen3_high_speed as driver
    class Board:
        def __init__(self, *a, **kw): pass
        def read_snapshot(self):
            return dict(module_indices=[13, 17], firmware='test',
                        modules=[dict(index=i, point_count=135) for i in (13, 17)])
    monkeypatch.setattr(driver, 'Gen3HighSpeedBoard', Board)
    count = [0]
    def sample(*_):
        count[0] += 1
        if count[0] > 10: raise KeyboardInterrupt()
        peaks = {6:(1.1, 1.1), 7:(0., 1.2), 9:(0., 1.5)}.get(count[0], (0., 0.))
        value = two_peaks(count[0], 100.+count[0]*.25, peaks)
        return value['sample_started_monotonic_s'], value['sample_finished_monotonic_s'], value['modules']
    monkeypatch.setattr(tactile_capture, 'sample_board', sample)
    monkeypatch.setattr(tactile_capture.time, 'sleep', lambda _:None)
    args = SimpleNamespace(output=tmp_path/'capture', port='FAKE', baudrate=921600,
        baseline_frames=5, interval=0., contact_on_n=.3, robot_state=None, patch_safety=True,
        press_to_force=True, bilateral_pressure=True)
    with pytest.raises(KeyboardInterrupt): tactile_capture.capture(args)
    rows = [json.loads(line) for line in (args.output/'samples.jsonl').read_text().splitlines()][1:]
    assert rows[0]['pressure_target_event']['reason'] == 'bilateral_force_target'
    assert rows[1]['pressure_limit_event']['reason'] == 'pressure_target_17'
    assert rows[2]['pressure_limit_event']['sequence'] == rows[1]['sequence']
    assert rows[3]['patch_safety_event']['reason'] == 'patch_overload_17'
    assert rows[4]['patch_safety_event']['sequence'] == rows[3]['sequence']
    checked_pressure_target(rows[2], bilateral=True)
    with pytest.raises(RuntimeError): checked_packet(rows[4], rows[4]['sample_finished_monotonic_s'], 'test')


@pytest.mark.parametrize('entry', ['tactile_scan.sh', 'close_until_patch.sh'])
def test_shell_rejects_incomplete_mode_before_hardware(entry):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(['bash', str(root/entry), '--bilateral-pressure'],
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 2 and '需要--press-to-force' in result.stderr


@pytest.mark.parametrize('mode', ['pressure', 'contact'])
@pytest.mark.parametrize('entry', ['tactile_scan.sh', 'close_until_patch.sh'])
def test_real_shell_passes_identical_mode_to_collector_and_executor(tmp_path, entry, mode):
    root = Path(__file__).resolve().parents[1]
    scripts = tmp_path/'visuo_franka'
    scripts.mkdir()
    (tmp_path/'calibration_handoff_20261017/results').mkdir(parents=True)
    shutil.copyfile(root/entry, scripts/entry)
    # Substitute every hardware/runtime boundary, preserving the actual shell
    # parsing, readiness loop and collector/executor argument construction.
    helper = tmp_path/'stub.py'
    helper.write_text('''import json, os, signal, sys
from pathlib import Path
kind, *args = sys.argv[1:]
if kind == 'python' and args[0].endswith('tactile_capture.py'):
    Path(os.environ['TEST_COLLECTOR_ARGS']).write_text(json.dumps(args))
    signal.signal(signal.SIGTERM, lambda *a:sys.exit(0))
    signal.pause()
elif kind == 'docker' and args[0] == 'exec':
    Path(os.environ['TEST_EXECUTOR_ARGS']).write_text(json.dumps(args))
elif kind == 'docker' and args[0] == 'inspect':
    print('true')
''')
    (scripts/'python.sh').write_text('exec python3 "$TEST_STUB" python "$@"\n')
    commands = tmp_path/'bin'
    commands.mkdir()
    for name, source in {
        'docker':'#!/usr/bin/env bash\nexec python3 "$TEST_STUB" docker "$@"\n',
        'cat':'#!/usr/bin/env bash\nif [[ "$1" == /sys/kernel/realtime ]]; then echo 1; else exec /usr/bin/cat "$@"; fi\n',
    }.items():
        path = commands/name
        path.write_text(source)
        path.chmod(0o755)
    baseline = tmp_path/'baseline.json'
    baseline.write_text('{}')
    collector, executor = tmp_path/'collector.json', tmp_path/'executor.json'
    env = dict(os.environ, PATH=str(commands)+os.pathsep+os.environ['PATH'],
        VISUO_TACTILE_BASELINE=str(baseline), TEST_STUB=str(helper),
        TEST_COLLECTOR_ARGS=str(collector), TEST_EXECUTOR_ARGS=str(executor))
    env.pop('VISUO_TACTILE_MODULE_MAP', None)
    flags = ['--bilateral-contact'] if mode == 'contact' else ['--press-to-force', '--bilateral-pressure']
    result = subprocess.run(['bash', str(scripts/entry), *flags],
                            env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout+result.stderr
    for path in (collector, executor):
        args = json.loads(path.read_text())
        assert all(args.count(flag) == 1 for flag in flags)
        assert ('--bilateral-contact' in args) is (mode == 'contact')
        assert ('--press-to-force' in args) is (mode == 'pressure')
        assert '--execute' not in args


def test_current_session_passes_bilateral_mode_to_scan_and_stays_single_site(tmp_path):
    root = Path(__file__).resolve().parents[2]
    session = tmp_path/'calibration_handoff_20261017/results/session'
    session.mkdir(parents=True)
    scripts = tmp_path/'visuo_franka'
    scripts.mkdir()
    source = root/'calibration_handoff_20261017/results/tactile_reconnect_20261215_140923/run.sh'
    if not source.exists():
        pytest.skip('Requires local single-site session wrapper')
    shutil.copyfile(source, session/'run.sh')
    (scripts/'python.sh').write_text('exit 0\n')
    report = tmp_path/'args'
    (scripts/'tactile_scan.sh').write_text('printf "%s\\n" "$@" > "$TEST_ARGUMENT_REPORT"\n')
    result = subprocess.run(['bash', str(session/'run.sh')],
        env=dict(os.environ, TEST_ARGUMENT_REPORT=str(report)), capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert report.read_text().splitlines() == ['--single-site', '--continuous-close',
        '--bilateral-contact', '--relative-unload']
