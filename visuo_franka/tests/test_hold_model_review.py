from types import SimpleNamespace
import numpy as np
import pytest
from hold_model_review import explain, model_review
from test_static_hold import hold_reference, state


def test_joint_rejection_distinguishes_one_axis_from_combined_torque():
    # Recorded rejection before any wrench could be calculated.
    d = dict(code=2, finite=False)
    assert explain(d) == '关节力矩与重力差超限'  # v7
    d['joint_delta_nm'] = [-.1523, -1.006981, -.4876, .3657, .2008, .0028, .0812]
    assert '第2关节绝对差 1.006981 Nm > 1 Nm' in explain(d)
    assert '≤ 1.5 Nm' in explain(d)
    d['joint_delta_nm'] = [.75]*7
    assert '≤ 1 Nm' in explain(d) and '> 1.5 Nm' in explain(d)


@pytest.mark.parametrize('fault', ['none', 'over', 'running', 'mismatch', 'read_error', 'margin', 'old_plugin', 'false_pass'])
def test_model_only_review_checks_controller_and_unloads_even_on_error(fault):
    origin = state()
    origin['arm_id'] = 'panda_2'
    reference = hold_reference()
    margin = fault in ('margin','old_plugin','false_pass')
    reference['measured_torque_nm'][0] = .24 if fault=='false_pass' else .21 if fault=='over' or margin else .15
    j = np.eye(6,7)
    j[0,0] = .1
    calls = []
    def get(path):
        if fault=='read_error':
            raise RuntimeError('missing')
        limits = dict(joint_limit_nm=1.1, reference_limit_n=2.3, task_limit_n=2.5) if margin and fault!='old_plugin' else {}
        return dict(finite=True, code=4 if fault=='over' else 0, gravity_nm=[0.]*7, **limits,
                    jacobian_col_major=j.flatten(order='F').tolist(), torque_nm=0.,
                    unexplained_nm=0., force_n={'over':2.1,'mismatch':.12,'false_pass':2.4}.get(fault,2.1 if margin else 1.5))
    ros = SimpleNamespace(set_param=lambda p,c: calls.append(c['type']), get_param=get,
                          delete_param=lambda p:calls.append('clean'))
    listing = lambda: SimpleNamespace(controller=[SimpleNamespace(name='other',state='running')] if fault=='running' else [])
    def service(action):
        def call(name):
            calls.append(action)
            return SimpleNamespace(ok=True)
        return call
    def run():
        return model_review(ros, reference, origin, listing, service('load'), service('unload'), margin)
    if fault in ('none','over','margin'):
        result = run()
        if margin: assert '≤ 2.3 N' in result['message']
        assert ('> 2 N' in result['message']) == (fault=='over')
        assert not result['motion_controller_started']
    else:
        with pytest.raises(RuntimeError):
            run()
    assert calls == ([] if fault=='running' else ['franka_example_controllers/TactileHoldReview','load','unload','clean'])


@pytest.mark.parametrize('force,changed', [(1.9,False),(2.28742,False),(2.28742,True)])
def test_readonly_wrench_diagnostic_never_promotes_joint_rejection(tmp_path, monkeypatch, force, changed):
    import json
    import sys
    import hold_model_review as review
    monkeypatch.delenv('VISUO_HOLD_REVIEW_ARCHIVE',raising=False)
    monkeypatch.setitem(sys.modules,'controller_manager_msgs.srv',
                        SimpleNamespace(LoadController=object,UnloadController=object))
    calls=[]
    def inspect(*args, stationary_margin):
        calls.append(stationary_margin)
        model = dict(code=2, finite=False, joint_limit_nm=1., reference_limit_n=2.,
                     joint_delta_nm=[0.,-1.03,0.,.35,0.,0.,0.], gravity_nm=[0.]*7)
        if stationary_margin:
            model.update(code=0,finite=True,force_n=force,torque_nm=.33,unexplained_nm=.24)
            if changed: model['gravity_nm'][0] = .1
        return dict(model=model,reference_id='one',message='joint rejected')
    monkeypatch.setattr(review,'model_review',inspect)
    def run():
        return review.review_preflight(SimpleNamespace(ServiceProxy=lambda *a:None),None,{}, {},tmp_path)
    if changed:
        with pytest.raises(RuntimeError,match='模型不同'):run()
    else:
        reply=run()
        assert reply['model']['code']==2 and not reply['model']['finite']
        assert reply['diagnostic_only']['force_n']==force
        assert ('> 标准上限' in reply['message']) == (force>2.)
    assert calls==[False,True]
    assert json.loads((tmp_path/'hold_model_review.json').read_text())['model']['code']==2
