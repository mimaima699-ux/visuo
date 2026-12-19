from pathlib import Path
import json
import subprocess

import numpy as np
import pytest

from active_touch_startup import TRACE_COLUMNS, decode_trip_diagnostic, decode_trip_trace
from hold_handoff import exit_request, verify_exit, wait_report, explain_timeout
from hold_qualification import qualification, check_stop_trace

ROOT = Path(__file__).resolve().parents[2]
SESSION = ROOT/'calibration_handoff_20261017/results/tactile_reconnect_20261217_191915'


def diagnostic(elapsed=3.120, stable=True):
    return [4,0,0,.001,round(1000*elapsed),elapsed,0,255,2,.003,.001,3,0,100.,
            .01,.0001,.01,.005,.006,.001,12,1,.10 if stable else .01,.02,2,int(stable)]


def normal_trace(elapsed=3.120):
    width = len(TRACE_COLUMNS)
    rows = np.zeros((128, width))
    rows[:,0] = round(elapsed*1000) - np.arange(127,-1,-1)
    rows[:,1] = .001
    rows[:,2] = rows[:,0]/1000
    rows[:,5] = 255
    for name in ('target_valid','torque_calculated'):
        rows[:, TRACE_COLUMNS.index(name)] = 1
    return [1,width,128,0,100.] + [0.]*29 + rows.ravel().tolist()


def test_compiled_handoff_uses_real_eigen_interfaces_and_restarts_quiet_interval(tmp_path):
    code = tmp_path/'handoff.cpp'
    code.write_text(r'''
#include <cassert>
#include <Eigen/Core>
#include <franka_example_controllers/tactile_handoff.h>
int main() {
  using Vector = Eigen::Matrix<double,7,1>;
  Vector reported = Vector::Zero(), sent = Vector::Zero();
  const Eigen::Map<const Vector> previous(reported.data());
  franka_example_controllers::TactileHandoff h;
  auto tick = [&](){ h.update(.001,.00008,.01,.005,true,.0005,previous,sent); };
  auto settle = [&](){
    for (int i=0;i<80;++i) tick();
    assert(!h.ready()); tick(); assert(h.ready());
  };
  settle();
  h.update(.001,0.,0.,.00501,true,0.,previous,sent);
  assert(!h.ready() && h.rawAboveLimit()==1);
  settle();
  sent[4]=.051; tick(); assert(!h.ready());
  sent[4]=0.; settle();
  reported[4]=sent[4]=.081; tick(); assert(!h.ready());
  for (int i=0;i<79;++i) tick();
  assert(!h.ready()); tick(); assert(h.ready());
  assert(h.counts()[h.Band]==1 && h.counts()[h.Raw]==1 && h.counts()[h.Gap]==1);
  // A fresh 80ms suffix can be valid even if a much older command differs.
  for (int i=0;i<200;++i) {
    reported[4]=sent[4]=.081+.0008*i;
    tick();
    assert(h.ready() && h.band()<=.08);
  }
  assert(h.longest()>=.080);
  h.update(.001,0.,0.,0.,true,.00051,previous,sent); settle();
  h.update(.0021,0.,0.,0.,true,0.,previous,sent); settle();
  h.update(.001,.000081,0.,0.,true,0.,previous,sent); settle();
  h.update(.001,0.,0.,0.,false,0.,previous,sent); settle();
  sent[1]=NAN; tick(); assert(!h.ready() && h.rawAboveLimit()==1);
  h.reset(); assert(!h.ready() && h.rawAboveLimit()==0 && h.longest()==0.);
  for (auto n:h.counts()) assert(n==0);
  h.update(.003,.00009,.02,.006,true,.0006,previous,sent);
  assert(h.lastMask()==(1+2+4+8+32+64));
}
''')
    include = ROOT/'calibration_handoff_20261017/src/franka_ros/franka_example_controllers/include'
    subprocess.run(['g++','-std=c++14','-Wall','-Wextra','-Werror','-O2','-I',str(include),
                    '-isystem','/usr/include/eigen3',str(code),'-o',str(tmp_path/'check')],check=True)
    subprocess.run([str(tmp_path/'check')],check=True)


def test_exit_only_accepts_fresh_same_session_sample():
    d = decode_trip_diagnostic(diagnostic())
    assert exit_request((d,103.121),103.13,99.9) is d
    assert exit_request((d,103.121),103.13,100.1) is None
    assert exit_request((d,103.16),103.161,99.9) is None
    assert exit_request((dict(d,handoff_ready=False),103.121),103.13,99.9) is None
    with pytest.raises(ValueError):
        decode_trip_trace(normal_trace())


@pytest.mark.parametrize('column,value',[(22,.079),(23,.081),(24,1.5),(24,-1),(25,2),(1,4),(21,0)])
def test_invalid_ready_diagnostic(column,value):
    data = diagnostic()
    data[column] = value
    with pytest.raises(ValueError):
        decode_trip_diagnostic(data)


@pytest.mark.parametrize('fault', ['jump','late','different','no_trace','offset','ok'])
def test_terminal_evidence_and_stopped_position_both_required(fault):
    d = decode_trip_diagnostic(diagnostic())
    request = decode_trip_diagnostic(diagnostic(3.11))
    trace = decode_trip_trace(normal_trace(),allow_normal_stop=True)
    if fault == 'jump':
        trace['samples'][-3][TRACE_COLUMNS.index('commanded_torque2_nm')] = .06
    if fault == 'late':
        trace['samples'][-1][TRACE_COLUMNS.index('tcp_speed_m_s')] = .0051
    if fault == 'different':
        trace['controller_start_monotonic_s'] -= 1.
    if fault in ('jump','late','different'):
        with pytest.raises(ValueError):
            verify_exit(trace,request,d)
        return
    result = dict(completed=True,stop_confirmed=True,stationary_margin=True,handoff_check=True,
                  controller_trip_code=0,hold_duration_s=3.11,trip_diagnostic=d)
    if fault != 'no_trace':
        result.update(handoff=verify_exit(trace,request,d),rt_trace_received=True)
    def after():
        return dict(within_origin_tolerance=fault!='offset')
    if fault == 'no_trace':
        with pytest.raises(RuntimeError,match='交接未验证') as exc:
            qualification(lambda:result,after,True)
        assert 'idle_after' in exc.value.hold_check_summary
    else:
        summary = qualification(lambda:result,after,True)
        assert summary['handoff_verified'] and not summary['translation_eligible']
        assert summary['hold_check_passed'] == (fault=='ok')


def test_entry_points_do_not_admit_motion_or_cross_modes():
    for script, args in [(ROOT/'visuo_franka/fixed_aperture.sh',['--handoff-check','--translation-check']),
                         (ROOT/'visuo_franka/repair_fixed_aperture_rt.sh',['--handoff-preflight','--execute','--path-clear'])]:
        assert subprocess.run(['bash',str(script),*args],timeout=3).returncode in (2,4)


@pytest.mark.skipif(not SESSION.exists(), reason='Requires local handoff wrappers')
def test_session_wrappers_reject_execution_without_clearance():
    for script, args in [(SESSION/'review_handoff.sh',['--execute','--path-clear']),
                         (SESSION/'hold_handoff.sh',['--execute'])]:
        assert subprocess.run(['bash',str(script),*args],timeout=3).returncode in (2,4)
    subprocess.run(['bash',str(SESSION/'hold_handoff.sh')],check=True,timeout=3)


def test_replay_switch_timing_uses_confirmation_and_requires_post_stop_feedback():
    control = SESSION.parent/'hold_check_20261217_200041_44117/control'
    if not control.exists():
        pytest.skip('Requires local stop transition recording')
    origin = json.loads((control/'plan.json').read_text())['origin_robot']
    data = json.loads((control/'stop_transition.json').read_text())
    confirmed = data['stop_checked_monotonic_s']
    frames = data['frames']
    review = check_stop_trace(origin, confirmed-.01, frames, confirmed_at=confirmed)
    assert review['first_outside_after_confirmation_s'] == pytest.approx(.075747, abs=1e-6)
    assert review['peak_after_confirmation_s'] == pytest.approx(.126182, abs=1e-6)
    assert review['max_offset_m'] == pytest.approx(.00035611, abs=1e-9)
    with pytest.raises(RuntimeError):
        check_stop_trace(origin, confirmed, frames, confirmed_at=frames[-1]['received']+.001)


def test_v10_diagnostic_preserves_last_cause_and_excludes_idle_update():
    data = diagnostic()
    data[0] = 5
    data += [0,1,2,2,10,23,0,4,.1,32+128]
    d = decode_trip_diagnostic(data)
    assert d['handoff_rejections']['window_speed'] == 23
    assert d['handoff_last_rejection'] == ['window_speed','torque_band']
    assert exit_request((d,103.121),103.130,99.9) is d
    trace = decode_trip_trace(normal_trace(),allow_normal_stop=True)
    with pytest.raises(ValueError):
        verify_exit(trace,d,dict(d,robot_mode=1))
    assert verify_exit(trace,d,d)['verified']
    data[4] += 10
    data[31] += 3
    last = decode_trip_diagnostic(data)
    report = wait_report((last,103.13),103.133,99.9,d)
    assert report['observed_updates'] == 10 and '窗口速度3次' in explain_timeout(report)
    assert '力矩波动' not in explain_timeout(report)
    with pytest.raises(ValueError):
        verify_exit(trace,d,dict(last,update_count=d['update_count']))
    data[35] = 256
    with pytest.raises(ValueError):
        decode_trip_diagnostic(data)


def test_replay_v9_209ms_switch_gap_preserves_first_idle_but_never_qualifies():
    control = SESSION.parent/'hold_check_20261217_212637_71776/control'
    if not control.exists():
        pytest.skip('Requires local stop transition recording')
    origin = json.loads((control/'plan.json').read_text())['origin_robot']
    data = json.loads((control/'stop_transition.json').read_text())
    args = origin, data['trace_since_monotonic_s'], data['frames']
    confirmed = data['stop_checked_monotonic_s']
    with pytest.raises(RuntimeError,match='反馈间断'):
        check_stop_trace(*args,confirmed_at=confirmed)
    stop = check_stop_trace(*args,confirmed_at=confirmed,diagnostic_only=True)
    assert stop['max_feedback_gap_s'] == pytest.approx(.209384577)
    assert stop['max_offset_m'] == pytest.approx(.0000102756, abs=1e-10)
    assert not stop['coverage_complete']
    def after():
        return dict(stop_transition=stop,within_origin_tolerance=True,final_offset_m=.00001)
    def hold():
        return dict(completed=True,stop_confirmed=True,stationary_margin=True,hold_duration_s=3.1,
                    controller_trip_code=0)
    with pytest.raises(RuntimeError,match='切换反馈') as error:
        qualification(hold,after)
    summary = error.value.hold_check_summary
    assert summary['idle_after']['final_offset_m']==.00001
    assert not summary['hold_check_passed'] and not summary['translation_eligible']
