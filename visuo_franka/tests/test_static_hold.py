"""Unloaded-only calibration, frozen reference and actual C++ task caps."""
import copy
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from static_hold import capture_reference, checked_reference
from test_close_patch import Clock, packet
from test_fixed_aperture import state


def hold_reference():
    return dict(schema='tactile-static-hold-v1', reference_id='test-unloaded', unloaded=True,
        session_id='test', sample_count=25, span_s=.6, captured_monotonic_s=0.,
        q_rad=[0.]*7, measured_torque_nm=[0.]*7, torque_mad_nm=[0.]*7,
        torque_span_80_nm=[0.]*7, q_range_rad=0.,
        m_ee_kg=.73, m_load_kg=0., m_total_kg=.73, F_x_Ctotal_m=[0.,0.,.03])


def hold_state():
    r = hold_reference()
    return {k:r[k] for k in ['measured_torque_nm','m_ee_kg','m_load_kg','m_total_kg','F_x_Ctotal_m']}


@pytest.mark.parametrize('fault', [None, 'touch', 'move', 'velocity', 'torque', 'model', 'duplicate',
                                   'stale', 'missing', 'unstable', 'idle', 'tactile_frozen'])
def test_reference_only_uses_unique_fresh_stationary_unloaded_samples(fault):
    c, origin, calls = Clock(), state(), []
    def read_state():
        stamp = 100. if fault=='duplicate' else c()
        r = state(stamp)
        r['hold_state'] = hold_state()
        # One isolated sensor outlier cannot set the compensation median.
        r['hold_state']['measured_torque_nm'] = [-.4]*7 if c() > 100.01 else [.5]*7
        if fault=='move': r['O_T_EE'][0][3]=.0002
        if fault=='velocity': r['dq_rad_s'][2]=.011
        if fault=='torque': r['hold_state']['measured_torque_nm'][2]=float('nan')
        if fault=='model' and c()>100.1: r['hold_state']['m_load_kg']=.01
        if fault=='stale': r['arm_received_monotonic_s']=c()-.3
        if fault=='missing': r.pop('hold_state')
        if fault=='unstable': r['hold_state']['measured_torque_nm']=[.4*(-1)**int(c()*100)]*7
        return r
    def read_packet():
        return packet(1 if fault=='tactile_frozen' else int(c()*1000), c(),
                      (1,0) if fault=='touch' else (0,0), .4)
    def idle():
        calls.append(c())
        if fault=='idle' and len(calls)>1: raise RuntimeError('other controller')
    def run():
        return capture_reference(read_state,read_packet,origin,lambda:False,idle,c,c.sleep)
    if fault:
        with pytest.raises((ValueError, RuntimeError)): run()
    else:
        result=run()
        assert result['sample_count']>=20 and .6<=result['span_s']<.62
        np.testing.assert_allclose(result['measured_torque_nm'],[-.4]*7)
        assert len(calls)==2


@pytest.mark.parametrize('fault', ['evidence','shape','mad','span','model'])
def test_corrupt_reference_is_rejected_before_enabling_controller(fault):
    r=hold_reference()
    if fault=='evidence': r['unloaded']=False
    if fault=='shape': r['q_rad'].pop()
    if fault=='mad': r['torque_mad_nm'][0]=.151
    if fault=='span': r['span_s']=.59
    if fault=='model': r['m_total_kg']=.75
    with pytest.raises(ValueError): checked_reference(r)


def test_compiled_static_hold_removes_static_wrench_without_adding_gravity_or_raising_task_caps(tmp_path):
    root=Path(__file__).resolve().parents[2]
    includes=root/'calibration_handoff_20261017/src/franka_ros/franka_example_controllers/include'
    source=tmp_path/'static_hold.cpp'
    source.write_text(r'''
#include <cassert>
#include <limits>
#include <franka_example_controllers/tactile_static_hold.h>
using namespace franka_example_controllers;
int main() {
  TactileJacobian j=TactileJacobian::Zero(); j.leftCols<6>().setIdentity();
  TactileJointTorque gravity; gravity << 0.,-30.,-.1,22.,.6,2.2,0.;
  TactileWrench load; load << -.3,-.2,.45,.02,-.1,-.03;
  TactileJointTorque measured=gravity+j.transpose()*load;
  measured[6]=.15; // Unobservable null-space sensor residual MUST be excluded.
  TactileWrench hold;
  assert(tactileStaticHold(j,measured,gravity,hold)==0);
  assert((hold-load).norm()<1e-12);
  // No motion/error => output is exactly the static correction; gravity is
  // already provided by libfranka and is NOT included a second time.
  assert((capTactileTask(hold)-load).norm()<1e-12);
  assert((j.transpose()*hold-(measured-gravity)).norm()>.14);
  const TactileWrench frozen=hold;
  TactileWrench contact; contact << 10.,0.,0.,0.,1.,0.;
  for (int i=0;i<1000;++i) {
    const TactileWrench task=capTactileTask(hold-contact);
    assert(task.head<3>().norm()<=2.+1e-12);
    assert(task.tail<3>().norm()<=.5+1e-12);
  }
  assert((hold-frozen).norm()==0.);
  auto bad=j; bad.row(5).setZero();
  assert(tactileStaticHold(bad,measured,gravity,hold)==3);
  assert(hold.norm()==0.);
  auto excess=measured; excess[0]=gravity[0]+1.01;
  assert(tactileStaticHold(j,excess,gravity,hold)==2);
  HoldCheckDetails details;
  excess=measured; excess[6]=.31;
  assert(tactileStaticHold(j,excess,gravity,hold,&details)==4);
  assert(details.finite && details.unexplained_nm>.3 && hold.norm()==0.);
  excess=measured; excess[3]=gravity[3]+.51;
  assert(tactileStaticHold(j,excess,gravity,hold,&details)==4);
  assert(details.torque_nm>.5 && details.unexplained_nm<.3 && hold.norm()==0.);
  auto scaled=j; scaled(0,0)=.1;
  assert(tactileStaticHold(scaled,measured,gravity,hold,&details)==4);
  assert(details.force_n>2. && details.torque_nm<.5 && hold.norm()==0.);
  const auto margin=HoldProfile::StationaryMargin;
  auto m=j; m(0,0)=.46;
  TactileJointTorque test=gravity; test[0]=1.04;
  assert(tactileStaticHold(m,test,gravity,hold,&details)==2);
  assert(tactileStaticHold(m,test,gravity,hold,&details,margin)==0);
  assert(details.force_n>2.25 && details.force_n<2.30);
  TactileWrench demand=hold; demand[0]+=1.; demand[3]=2.;
  assert(capTactileTask(demand,margin)[0]==2.50);
  assert(capTactileTask(demand,margin)[3]==.50);
  assert(capTactileTask(demand)[0]==2.);
  test[0]=1.07;
  assert(tactileStaticHold(m,test,gravity,hold,&details,margin)==4 && hold.isZero());
  test[0]=1.101;
  assert(tactileStaticHold(j,test,gravity,hold,&details,margin)==2 && hold.isZero());
  test[0]=1.09; test[1]+=1.09;
  assert(tactileStaticHold(j,test,gravity,hold,&details,margin)==2);
  test=gravity; test[6]+=.301;
  assert(tactileStaticHold(j,test,gravity,hold,&details,margin)==4);
  test=gravity; test[4]+=.501;
  assert(tactileStaticHold(j,test,gravity,hold,&details,margin)==4);
  excess=measured; excess[0]=std::numeric_limits<double>::quiet_NaN();
  assert(tactileStaticHold(j,excess,gravity,hold)==1);
}
''')
    binary=tmp_path/'hold'
    subprocess.run(['g++','-std=c++14','-O1','-Wall','-Wextra','-Werror',
        '-I/usr/include/eigen3','-I',str(includes),str(source),'-o',str(binary)],
        check=True,capture_output=True,text=True,timeout=60)
    subprocess.run([str(binary)],check=True,capture_output=True,text=True,timeout=5)
