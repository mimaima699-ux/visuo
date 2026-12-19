"""Small multi-site scan geometry and sequencing; no ROS or sensor I/O."""
import math
import time
import numpy as np

from active_touch_policy import closing_axis
from close_patch_policy import checked_packet, metrics
from trajectory import transform, rotation_distance


class ScanPoseError(RuntimeError):
    def __init__(self, reason, diagnostic):
        self.diagnostic = diagnostic
        super().__init__(reason)


def require_site_pose(state, reference, site):
    """Check a stationary site and keep the measured discrepancy on failure."""
    current = transform(state['O_T_EE'])
    origin = transform(reference['O_T_EE'])
    position_error = float(np.linalg.norm(current[:3, 3]-site['position_base_m']))
    angle = rotation_distance(origin, current)
    diagnostic = dict(site_index=site['index'], position_error_m=position_error,
        max_position_error_m=.0003, rotation_error_rad=angle, max_rotation_error_rad=.001,
        angle_method='validated_so3_projection_atan2',
        reference_O_T_EE=origin.tolist(), measured_O_T_EE=current.tolist(),
        reference_arm_received_monotonic_s=reference.get('arm_received_monotonic_s'),
        measured_arm_received_monotonic_s=state.get('arm_received_monotonic_s'))
    if position_error > .0003:
        raise ScanPoseError('实际位置与采样位置不一致', diagnostic)
    if not np.allclose(state['F_T_EE'], reference['F_T_EE'], atol=1e-6):
        raise ScanPoseError('工具坐标改变', diagnostic)
    if angle > .001:
        raise ScanPoseError('采样/规划期间姿态偏离本轮初始姿态：{:.6f}rad > 0.001rad'.format(angle), diagnostic)


def scan_plan(robot, single_site=False):
    start = transform(robot['O_T_EE'])
    # hand X lies in the pad plane. It does not require assigning module13 to
    # either finger or assuming an unverified sensor installation transform.
    flange = start @ np.linalg.inv(transform(robot['F_T_EE']))
    a = -math.pi/4
    tangent = flange[:3, :3] @ np.array([math.cos(a), math.sin(a), 0.])
    axis = closing_axis(robot)
    if abs(float(tangent @ axis)) > 1e-5:
        raise ValueError('换点方向与闭合轴不正交')
    offsets = [0.] if single_site else [0., .001, -.001]
    positions = [start[:3, 3]+tangent*d for d in offsets]
    return dict(schema='tactile-scan-plan-v1', arm_id='panda_2', reference_robot=robot,
                tangent_base=tangent.tolist(), closing_axis_base=axis.tolist(),
                sites=[dict(index=i, offset_m=d, position_base_m=p.tolist())
                       for i, (d, p) in enumerate(zip(offsets, positions))],
                mode='single-site-diagnostic' if single_site else 'three-site-scan',
                arm_reposition_planned=not single_site,
                max_site_offset_m=0. if single_site else .001,
                max_transfer_m=0. if single_site else .002,
                speed_m_s=.0005, release_total_width_m=.005,
                collision_checked=False, geometry_calibrated=False,
                full_object_pose_available=False)


class UnloadNotConfirmed(RuntimeError):
    def __init__(self, packet, reason):
        self.diagnostic = dict(sequence=packet['sequence'], reason=reason,
            modules={k:dict(contact=d['contact'], signal_n=d['signal_n'],
                            resultant_delta_n=d['resultant_delta_n'],
                            normal_sum_n=d['positive_normal_sum_n'],
                            active_indices=d['active_taxel_indices'])
                     for k,d in packet['detection'].items()})
        super().__init__(reason)


def require_unloaded(packet, now, session):
    checked_packet(packet, now, session)
    if any(v['contact'] for v in packet['detection'].values()):
        raise UnloadNotConfirmed(packet, '尚未确认两侧卸载，禁止开始接触扫描或机械臂换点')
    if any(v['count'] for v in metrics(packet).values()):
        raise UnloadNotConfirmed(packet, '仍有空间接触测点，禁止机械臂换点')


def wait_unloaded(read_packet, guard, session, record, after, timeout=12.,
                  clock=time.monotonic, pause=time.sleep, progress=lambda *_:None,
                  relative=None):
    """Wait while stationary, without changing zero or discarding a safety trip."""
    deadline = clock()+timeout
    good, last, seq_at = 0, -1, clock()
    latest, last_progress = None, -float('inf')
    while clock() < deadline:
        state = guard()
        packet = read_packet()
        checked_packet(packet, clock(), session)
        if packet['sequence'] < last:
            raise RuntimeError('卸载检查时触觉序号倒退')
        if packet['sequence'] > last:
            last, seq_at = packet['sequence'], clock()
            if packet['sample_started_monotonic_s'] < after:
                good = 0
                continue
            assessment = relative.observe(packet, state, clock()) if relative is not None else None
            try:
                require_unloaded(packet, clock(), session)
            except UnloadNotConfirmed as exc:
                good, latest = 0, exc.diagnostic
                if assessment is not None:
                    latest['relative_unload'] = assessment
                    if assessment['candidate']:
                        record(packet=packet, robot=state, consecutive=0, diagnostic=latest)
                        return dict(unloaded=True, mode='relative', sequence=last,
                                    relative_unload=assessment)
            else:
                good += 1
                latest = None
            record(packet=packet, robot=state, consecutive=good, diagnostic=latest)
            if clock()-last_progress >= 1.:
                last_progress = clock()
                progress(good, packet)
            if good >= 3:
                return dict(unloaded=True, mode='absolute', consecutive=good, sequence=last)
        if clock()-seq_at > .5:
            raise RuntimeError('卸载检查时触觉停止更新')
        pause(.02)
    exc = RuntimeError('张开后两侧卸载未确认；不换点、不重新归零')
    exc.diagnostic = dict(timeout_s=timeout, required_consecutive=3,
                          consecutive=good, last_unload=latest)
    raise exc


def execute_sites(plan, capture, unload, transfer, record):
    """Adapters must raise on failed stop, clearance, freshness or position checks.

    On any fault no subsequent adapter is called, including automatic release
    or return. Sequence termination and successful capture are separate.
    """
    reports = []
    for site in plan['sites']:
        result = capture(site)
        reports.append(dict(site=site, capture=result))
        record('site_complete', site=site, capture=result)
        if not result.get('stop_confirmed') or result.get('error'):
            raise RuntimeError('采集停止未确认或采集出错，终止换点')
        if 'no_progress' in result.get('reason', ''):
            raise RuntimeError('夹爪无有效进展，终止换点并保留本轮数据')
        unload(site)
        if site['index']+1 < len(plan['sites']):
            transfer(plan['sites'][site['index']+1])
    captured = all(r['capture'].get('completed') is True for r in reports)
    return dict(completed=captured, sequence_completed=True,
                reason='capture_targets_reached' if captured else 'capture_targets_not_reached',
                sites=reports, final_gripper_released=True,
                full_object_pose_available=False)
