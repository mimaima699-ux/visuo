"""Query the connected model at a recorded q without starting any controller."""
import json
from pathlib import Path
import uuid

import numpy as np

from static_hold import checked_reference
from trajectory import transform


def explain(d):
    code = d.get('code')
    if code == 2 and 'joint_delta_nm' in d:
        delta = np.asarray(d['joint_delta_nm'], dtype=float)
        if delta.shape != (7,) or not np.isfinite(delta).all():
            return '关节力矩与重力差超限，明细无效'
        joint = int(np.argmax(np.abs(delta)))
        peak, norm = abs(delta[joint]), np.linalg.norm(delta)
        limit = d.get('joint_limit_nm', 1.)
        return ('关节力矩与重力差超限，第{}关节绝对差 {:.6f} Nm {} {:g} Nm，'
                '七关节差值范数 {:.6f} Nm {} 1.5 Nm').format(
                    joint+1, peak, '>' if peak > limit else '≤', limit, norm, '>' if norm > 1.5 else '≤')
    if code in (1, 2, 3):
        return {1: '模型或反馈包含无效数值', 2: '关节力矩与重力差超限', 3: '当前姿态的雅可比矩阵接近奇异'}[code]
    if d.get('finite') is not True:
        return '静态补偿计算无效'
    checks = [('force_n', '补偿力', d.get('reference_limit_n', 2.), 'N'), ('torque_nm', '补偿力矩', .5, 'Nm'),
              ('unexplained_nm', '未解释关节力矩', .3, 'Nm')]
    return '，'.join('{} {:.6f} {} {} {:g} {}'.format(
        label, d[key], unit, '>' if d[key] > limit else '≤', limit, unit)
        for key, label, limit, unit in checks)


def model_review(ros, reference, origin, listing, load, unload, stationary_margin=False):
    checked_reference(reference)
    if origin['arm_id'] != 'panda_2':
        raise RuntimeError('保存的记录不属于本机机械臂')
    name = 'tactile_hold_review_'+uuid.uuid4().hex
    path = '/panda_2/'+name
    config = {k:reference[k] for k in ('q_rad', 'measured_torque_nm', 'm_total_kg', 'F_x_Ctotal_m')}
    config.update(type='franka_example_controllers/TactileHoldReview', arm_id='panda_2',
                  stationary_margin=stationary_margin,
                  tool_col_major=transform(origin['F_T_EE']).flatten(order='F').tolist())
    def idle():
        if any(c.state == 'running' and c.name != 'franka_state_controller'
               for c in listing().controller):
            raise RuntimeError('检测到运动控制器，停止模型复核')
    idle()
    ros.set_param(path, config)
    try:
        if not load(name).ok:
            raise RuntimeError('只读模型加载失败，请核对工具、负载配置及镜像版本')
        try:
            idle()
            d = ros.get_param(path+'/hold_review')
        finally:
            if not unload(name).ok:
                raise RuntimeError('只读模型插件卸载未确认')
    finally:
        ros.delete_param(path)
    idle()
    if d.get('code') not in (0, 1, 2, 3, 4):
        raise RuntimeError('模型复核没有返回有效结果')
    if stationary_margin and (d.get('joint_limit_nm'), d.get('reference_limit_n'),
                              d.get('task_limit_n')) != (1.1, 2.3, 2.5):
        raise RuntimeError('只读模型未确认独立原位检查限值')
    if d.get('finite') is True:
        j = np.array(d['jacobian_col_major']).reshape(6, 7, order='F')
        delta = np.subtract(reference['measured_torque_nm'], d['gravity_nm'])
        candidate = np.linalg.lstsq(j.T, delta, rcond=None)[0]
        residual = delta-j.T@candidate
        calculated = [np.linalg.norm(x) for x in (candidate[:3], candidate[3:], residual)]
        reported = [d[key] for key in ('force_n','torque_nm','unexplained_nm')]
        if not np.allclose(calculated, reported, rtol=1e-7, atol=1e-9):
            raise RuntimeError('离线复算与控制器模型不一致')
        if stationary_margin and d['code'] == 0 and (
                np.max(np.abs(delta)) > 1.1 or np.linalg.norm(delta) > 1.5 or
                np.linalg.svd(j, compute_uv=False).min() < .05 or
                any(x > limit for x, limit in zip(calculated, (2.3, .5, .3)))):
            raise RuntimeError('独立复算发现保持参考超限')
        d.update(candidate_wrench_base=candidate.tolist(), joint_residual_nm=residual.tolist())
    elif d['code'] == 0:
        raise RuntimeError('缺少静态补偿数值，无法核验')
    return dict(reference_id=reference['reference_id'], model=d, message=explain(d),
                motion_controller_started=False, gripper_commanded=False)


def review_preflight(ros, listing, reference, origin, output, stationary_margin=False):
    from controller_manager_msgs.srv import LoadController, UnloadController
    from tactile_core import atomic_json
    prefix = '/panda_2/controller_manager/'
    load = ros.ServiceProxy(prefix+'load_controller', LoadController)
    unload = ros.ServiceProxy(prefix+'unload_controller', UnloadController)
    def save(label, ref, robot):
        review = model_review(ros, ref, robot, listing, load, unload,
                              stationary_margin=stationary_margin and label == 'hold_model_review')
        # The standard plugin stops before projecting the wrench on a joint
        # rejection. The v8 read-only plugin can report that missing diagnostic
        # for the SAME unloaded sample. Never replace the original verdict.
        model = review['model']
        if (label == 'hold_model_review' and not stationary_margin and
                model['code'] == 2 and model.get('joint_limit_nm') == 1. and
                model.get('reference_limit_n') == 2. and 'joint_delta_nm' in model):
            delta = np.asarray(model['joint_delta_nm'], dtype=float)
            if (delta.shape == (7,) and 1. < np.max(np.abs(delta)) <= 1.1 and
                    np.linalg.norm(delta) <= 1.5):
                atomic_json(output/(label+'.json'), review)
                diagnostic = model_review(ros, ref, robot, listing, load, unload,
                                          stationary_margin=True)
                projected = diagnostic['model']
                if (diagnostic['reference_id'] != review['reference_id'] or
                        not np.allclose(projected['gravity_nm'], model['gravity_nm'], atol=1e-8, rtol=0)):
                    raise RuntimeError('两次只读诊断的空载参考或模型不同，停止复核')
                if projected.get('finite') is True:
                    force = projected['force_n']
                    review['diagnostic_only'] = dict(force_n=force, torque_nm=projected['torque_nm'],
                        unexplained_nm=projected['unexplained_nm'], reference_limit_n=2.)
                    review['message'] += ('；同一帧组只读复算：补偿力 {:.6f} N {} 标准上限 2 N；'
                                          '原预检仍未通过').format(force, '>' if force > 2. else '≤')
        atomic_json(output/(label+'.json'), review)
        print(('历史故障复算' if label == 'hold_replay' else '本次空载预检')+'，'+review['message'], flush=True)
        return review
    import os
    archive = os.environ.get('VISUO_HOLD_REVIEW_ARCHIVE')
    if archive:
        folder = Path(archive)
        save('hold_replay', json.loads((folder/'hold_reference.json').read_text()),
             json.loads((folder/'plan.json').read_text())['origin_robot'])
    return save('hold_model_review', reference, origin)
