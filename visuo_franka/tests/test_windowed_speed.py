"""Compile the candidate guard, replay measured idle states and inject motion."""
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from active_touch_startup import decode_trip_diagnostic, trip_message
from hold_qualification import qualification

ROOT=Path(__file__).resolve().parents[2]
INCLUDE=ROOT/'calibration_handoff_20261017/src/franka_ros/franka_example_controllers/include'


@pytest.fixture(scope='module')
def compiled_guard(tmp_path_factory):
    directory=tmp_path_factory.mktemp('speed_guard')
    source=directory/'guard.cpp'
    source.write_text(r'''
#include <cassert>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <franka_example_controllers/tactile_windowed_speed.h>
using namespace franka_example_controllers;
int main(int argc,char**) {
  TactileWindowedSpeed guard;
  if (argc>1) {
    double dt,x,y,z,joint,raw;
    std::cout << std::setprecision(17);
    while (std::cin >> dt >> x >> y >> z >> joint >> raw) {
      const auto r=guard.update(dt,{{x,y,z}},joint,raw);
      std::cout << r.fault_mask << ' ' << r.window_speed << ' ' << r.window_span << ' '
                << r.ready << ' ' << r.peak_raw << ' ' << r.peak_window << '\n';
    }
    return 0;
  }
  // Immediate ceilings apply during the window warmup too.
  assert(guard.update(0.,{{0.,0.,0.}},.08001,0.).fault_mask==1);
  guard.reset();
  assert(guard.update(0.,{{0.,0.,0.}},0.,.01).fault_mask==2);
  guard.reset();
  for (int n=0;n<100;++n) {
    auto r=guard.update(n==0?0.:.001,{{0.,0.,0.}},0.,n==3?.006:0.);
    assert(r.fault_mask==0 && (n<10)==!r.ready);
    if(n==3) assert(r.pause_target);
  }
  assert(guard.reading().peak_raw==.006);
  guard.reset();
  // True net motion at 6mm/s trips after 10ms / 60um, even if raw dq is low.
  for (int n=0;n<=10;++n) {
    auto r=guard.update(n==0?0.:.001,{{.006*n*.001,0.,0.}},0.,.001);
    assert(r.fault_mask==(n==10?4u:0u));
  }
  guard.reset();
  // The norm, not each axis separately, limits a diagonal trajectory.
  for (int n=0;n<=10;++n) {
    auto r=guard.update(n==0?0.:.001,{{.004*n*.001,.004*n*.001,0.}},0.,.001);
    if (n==10) assert(r.fault_mask==4);
  }
  guard.reset();
  assert(!guard.reading().ready && guard.reading().peak_raw==0.);
  for (int n=0;n<1000;++n) {
    auto r=guard.update(n==0?0.:.001,{{n*.0000005,0.,0.}},0.,.0005);
    assert(!r.fault_mask);
  }
  assert(std::abs(guard.reading().window_speed-.0005)<1e-10);
}
''')
    binary=directory/'guard'
    subprocess.run(['g++','-std=c++14','-Wall','-Wextra','-Werror','-O2','-I',str(INCLUDE),
                    str(source),'-o',str(binary)],check=True,capture_output=True,text=True)
    return binary


def test_compiled_guard_warmup_ceiling_wrap_reset_and_true_motion(compiled_guard):
    subprocess.run([str(compiled_guard)],check=True,capture_output=True,text=True,timeout=5)


def test_actual_passive_capture_does_not_trip_candidate_on_observed_frames(compiled_guard):
    from plan import load_kinematics
    directory=ROOT/'calibration_handoff_20261017/results/passive_speed_20261215_203312_54382'
    if not directory.exists():
        pytest.skip('Requires local passive speed capture')
    rows=[json.loads(line) for line in (directory/'raw_states.jsonl').open()]
    kin=load_kinematics(ROOT)
    text=[];old_raw_stops=0
    for i,row in enumerate(rows):
        dt=0. if i==0 else row['robot_time_s']-rows[i-1]['robot_time_s']
        pose,j=kin._fk_jacobian(row['q_rad']); raw=np.linalg.norm((j@row['dq_rad_s'])[:3])
        old_raw_stops += int(raw>.005)
        values=[dt,*pose[:3,3],np.max(np.abs(row['dq_rad_s'])),raw]
        text.append(' '.join(format(float(x),'.17g') for x in values))
    output=subprocess.run([str(compiled_guard),'replay'],input='\n'.join(text)+'\n',
                          check=True,capture_output=True,text=True,timeout=5)
    readings=np.array([[float(x) for x in line.split()] for line in output.stdout.splitlines()])
    assert len(readings)==3169 and old_raw_stops==3
    assert np.all(readings[:,0]==0)
    assert readings[-1,4]==pytest.approx(.005994540412221022)
    assert readings[-1,5] < .005
    # This checks observed records only, not the 1832 missing 1ms samples.


@pytest.mark.parametrize('mask,word',[(2,'0.01'),(4,'窗口'),(1,'关节')])
def test_v3_diagnostic_reports_exact_guard_and_peak(mask,word):
    raw=.0101 if mask==2 else .001
    values=[3,4,0,.001,44,.043,0,255,2,.081 if mask==1 else .003,raw,3,mask,100.,
            .01,.006 if mask==4 else .001,.01,.005,max(.006,raw),.006 if mask==4 else .001,2,1]
    d=decode_trip_diagnostic(values)
    assert d['speed_guard_mode']=='windowed_hold_check'
    assert word in trip_message(4,d)
    assert d['tcp_speed_limit_m_s']==.01 and d['window_tcp_limit_m_s']==.005


@pytest.mark.parametrize('bad',[False,True])
def test_qualification_needs_live_v3_evidence_before_passing(bad):
    d=decode_trip_diagnostic([3,0,0,.001,3010,3.01,0,255,2,.003,.001,3,0,100.,
                             .01,.001,.01,.005,.006,.001,5,1])
    if bad: d['window_ready']=False
    def hold(): return dict(completed=True,stop_confirmed=True,controller_trip_code=0,
                            hold_duration_s=3.01,trip_diagnostic=d)
    if bad:
        with pytest.raises(RuntimeError,match='实时证据'): qualification(hold,lambda:{},True)
    else:
        s=qualification(hold,lambda:{},True)
        assert s['hold_check_passed'] and not s['exploration_started']
        assert s['raw_rt_tcp_limit_m_s']==.01 and s['window_tcp_limit_m_s']==.005


@pytest.mark.parametrize('execute,failed_build',[(False,False),(True,False),(True,True)])
def test_repair_builds_and_preflights_before_hold_never_full_exploration(tmp_path,execute,failed_build):
    from test_control_scripts import shell_workspace
    root,env=shell_workspace(tmp_path,'repair_hold_speed.sh')
    stages=tmp_path/'stages'
    env.update(STAGES=str(stages),BUILD_EXIT='17' if failed_build else '0')
    (root/'visuo_franka/repair_fixed_aperture_rt.sh').write_text(
        '#!/usr/bin/env bash\necho "update $*" >> "$STAGES"\nexit "$BUILD_EXIT"\n')
    session=root/'calibration_handoff_20261017/results/tactile_reconnect_20261215_140923'
    session.mkdir()
    (session/'run_hold_check.sh').write_text('#!/usr/bin/env bash\necho "hold $*" >> "$STAGES"\n')
    command=['bash',str(root/'visuo_franka/repair_hold_speed.sh')]
    if execute: command+=['--execute','--path-clear']
    run=subprocess.run(command,env=env,text=True,capture_output=True,timeout=5)
    assert run.returncode==(17 if failed_build else 0),run.stderr
    expected=['update ']
    if execute and not failed_build: expected+=['hold --windowed-speed-guard --execute --path-clear']
    assert stages.read_text().splitlines()==expected
    assert not Path(env['DOCKER_CALLS']).exists()


@pytest.mark.parametrize('entry,args',[
    ('visuo_franka/fixed_aperture.sh',['--windowed-speed-guard']),
    ('calibration_handoff_20261017/results/tactile_reconnect_20261215_140923/run_fixed_aperture.sh',
     ['--windowed-speed-guard']),
    ('visuo_franka/repair_hold_speed.sh',['--execute'])])
def test_invalid_execution_or_probe_mode_rejected_before_hardware(entry,args):
    if entry.startswith('calibration_handoff_20261017/results/') and not (ROOT/entry).exists():
        pytest.skip('Requires local session wrapper')
    run=subprocess.run(['bash',str(ROOT/entry),*args],text=True,capture_output=True,timeout=5)
    assert run.returncode==4 and ('未访问硬件' in run.stderr or '只允许独立' in run.stderr)
