"""Measured invariants shared by the planner and ROS executor; no ROS imports."""
import numpy as np
from trajectory import transform, rotation_distance


def require_fixed_hand(robot, origin):
    pose, anchor = transform(robot['O_T_EE']), transform(origin['O_T_EE'])
    fingers = np.asarray(robot['finger_positions_m'], dtype=float)
    start_fingers = np.asarray(origin['finger_positions_m'], dtype=float)
    if (fingers.shape != (2,) or not np.isfinite(fingers).all() or
            start_fingers.shape != (2,) or not np.isfinite(start_fingers).all() or
            np.any(fingers < 0) or np.any(fingers > .041) or
            not np.isclose(fingers.sum(), robot['width_m'], atol=1e-5) or
            abs(robot['width_m']-origin['width_m']) > .00015 or
            np.max(np.abs(fingers-start_fingers)) > .00015 or
            rotation_distance(anchor, pose) > .01 or
            not np.allclose(transform(robot['F_T_EE']), transform(origin['F_T_EE']), atol=1e-6)):
        raise RuntimeError('固定开口探索的手指位置、朝向或工具坐标改变')
    return pose


def checked_action(decision, origin, current):
    """Never trust a host planner to relax the physical executor's envelope."""
    if decision.get('action') != 'translate_probe_retract':
        raise ValueError('规划器动作类型无效')
    if (not np.isfinite(decision['fixed_width_m']) or
            abs(decision['fixed_width_m']-origin['width_m']) > 1e-8):
        raise ValueError('规划器改变夹爪开口')
    anchor, now = transform(origin['O_T_EE']), require_fixed_hand(current, origin)
    waypoint = transform(decision['waypoint_hand_pose_base'])
    direction = np.asarray(decision['probe_direction_base'], dtype=float)
    travel = float(decision['max_probe_travel_m'])
    if (direction.shape != (3,) or not np.isfinite(direction).all() or
            not np.isclose(np.linalg.norm(direction), 1.)):
        raise ValueError('规划器方向无效：需要有限的三维单位向量')
    if not 0 < travel <= .002:
        raise ValueError('规划器试探距离无效：{}m，要求0至0.002m'.format(travel))
    angle = rotation_distance(anchor, waypoint)
    if angle > 1e-6:
        raise ValueError('规划器目标朝向改变：{:.9g}rad > 1e-6rad；固定开口探索仅允许平移'.format(angle))
    endpoint = waypoint[:3, 3]+direction*travel
    if (np.linalg.norm(waypoint[:3, 3]-now[:3, 3]) > .0021 or
            any(np.linalg.norm(p-anchor[:3, 3]) > .003+1e-8 for p in (waypoint[:3, 3], endpoint))):
        raise ValueError('规划动作超过本段或全局起点边界')
    return waypoint, direction, endpoint
