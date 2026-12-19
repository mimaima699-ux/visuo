"""Bounded translation decisions; camera-free and without resetting scan origin."""
from dataclasses import dataclass
import json
import time
from pathlib import Path

import numpy as np

from trajectory import transform, rotation_distance
from tactile_core import atomic_json


@dataclass(frozen=True)
class SmallStepBounds:
    max_segment_m: float = .001
    radius_from_origin_m: float = .003
    measured_margin_m: float = .0003

    def __post_init__(self):
        values = [self.max_segment_m, self.radius_from_origin_m, self.measured_margin_m]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError('小步范围必须为正有限数')
        if self.max_segment_m > .001 or self.radius_from_origin_m > .003 or self.measured_margin_m > .0003:
            raise ValueError('当前小步版本：每步≤1mm、距本轮固定原点≤3mm')

    def check(self, start, target, origin):
        start, target, origin = map(transform, (start, target, origin))
        if np.linalg.norm(target[:3, 3]-start[:3, 3]) > self.max_segment_m+1e-8:
            raise RuntimeError('本次自主平移超过单步上限')
        if any(np.linalg.norm(p[:3, 3]-origin[:3, 3]) > self.radius_from_origin_m+1e-8
               for p in (start, target)):
            raise RuntimeError('自主平移超出本轮固定原点范围；不能逐步重置原点扩大范围')
        if any(rotation_distance(origin, p) > .001 for p in (start, target)):
            raise RuntimeError('当前小步适配只执行固定姿态平移')

    def guard_measured(self, measured, start, origin):
        measured, start, origin = map(transform, (measured, start, origin))
        if (np.linalg.norm(measured[:3, 3]-start[:3, 3]) > self.max_segment_m+self.measured_margin_m or
                np.linalg.norm(measured[:3, 3]-origin[:3, 3]) > self.radius_from_origin_m+self.measured_margin_m):
            raise RuntimeError('自主平移实测位置越界')


def execute_small_translation(rospy, monitor, current_pose, target_pose, origin_robot,
                              robot_file, read_packet, unload_guard, record, path_clear):
    """Wire an adaptive translation into the existing ROS motion adapter.

    The original experiment origin remains fixed across all decisions. A true
    path-clear check must be supplied by the caller; freshness/contact guards
    run again inside the real adapter. No controller limits are changed.
    """
    from tactile_scan_arm import transfer
    bounds = SmallStepBounds()
    bounds.check(current_pose, target_pose, origin_robot['O_T_EE'])
    if not path_clear(current_pose, target_pose):
        raise RuntimeError('自主小步路径未通过检查')
    unload_guard(read_packet())
    result = transfer(rospy, monitor, dict(position_base_m=transform(target_pose)[:3, 3].tolist(),
        mode='adaptive_small_translation'), origin_robot, robot_file, read_packet,
        unload_guard, record, small_step_bounds=bounds)
    return dict(result, stop_confirmed=result.get('controller_stop_confirmed') is True)


def request_small_step_decision(directory, site, robot, guard, clock=time.monotonic, pause=time.sleep):
    """Request a host CAD decision while ROS remains unloaded and guarded."""
    directory = Path(directory)
    request_id = site['index']
    atomic_json(directory/'request.json', dict(request_id=request_id, site_index=site['index'], robot=robot))
    began = clock()
    while clock()-began <= 60.:
        guard()
        try:
            response = json.loads((directory/'response.json').read_text())
        except FileNotFoundError:
            response = {}
        if response.get('request_id') == request_id:
            if response.get('error'):
                raise RuntimeError('纯触觉规划失败：'+response['error'])
            return response['decision']
        pause(.02)
    raise RuntimeError('纯触觉规划60秒未返回，停止换点')


def execute_small_step_sites(origin_robot, capture, unload, decide, transfer, record, max_sites=16):
    """Close -> unload -> infer -> one small move; retain one global origin."""
    if not 1 <= max_sites <= 16:
        raise ValueError('自主小步最多16处')
    origin = transform(origin_robot['O_T_EE'])
    site = dict(index=0, position_base_m=origin[:3, 3].tolist(), mode='adaptive_small_translation')
    for _ in range(max_sites):
        result = capture(site)
        if result.get('stop_confirmed') is not True or result.get('error') or 'no_progress' in result.get('reason', ''):
            raise RuntimeError('采样出错或无闭合进展，禁止自主换点')
        unload(site)
        decision = decide(site)
        record('adaptive_decision', site=site, decision=decision)
        if decision['action'] == 'stop':
            return dict(completed=bool(decision.get('complete')), reason=decision['reason'],
                sites_captured=site['index']+1, final_gripper_released=True,
                full_object_pose_available=bool(decision.get('full_object_pose_available')))
        if decision['action'] != 'release_move_recontact':
            raise RuntimeError('纯触觉规划返回未知动作')
        if site['index']+1 >= max_sites:
            return dict(completed=False, reason='site_budget_exhausted', sites_captured=max_sites,
                        final_gripper_released=True, full_object_pose_available=False)
        target = transform(decision['target_hand_pose_base'])
        current = origin.copy()
        current[:3, 3] = site['position_base_m']
        SmallStepBounds().check(current, target, origin)
        next_site = dict(index=site['index']+1, position_base_m=target[:3, 3].tolist(),
                         mode='adaptive_small_translation', decision=decision)
        moved = transfer(next_site)
        if moved.get('completed') is not True or moved.get('controller_stop_confirmed') is not True:
            raise RuntimeError('自主换点执行或控制器停止未确认，禁止再次闭合')
        site = next_site
    raise RuntimeError('自主小步状态机异常')
