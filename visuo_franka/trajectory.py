"""ROS-independent absolute joint trajectories, shared by both Python runtimes."""
import math

import numpy as np

LOW = np.array([-2.85, -1.65, -2.85, -3.00, -2.85, -0.01, -2.85])
HIGH = np.array([2.85, 1.65, 2.85, -0.15, 2.85, 3.65, 2.85])
MAX_VELOCITY = 0.12
MAX_ACCELERATION = 0.3
SCHEMA = "visuo-franka-joints-v1"


def joints(value):
    q = np.asarray(value, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("关节目标必须是 7 个有限数值，单位 rad")
    if np.any(q < LOW) or np.any(q > HIGH):
        raise ValueError("关节目标超出交接包的软件边界: {}".format(q.tolist()))
    return q


def transform(value):
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("位姿必须是有限的 4×4 齐次矩阵")
    rotation = matrix[:3, :3]
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("位姿矩阵最后一行必须是 [0,0,0,1]")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(rotation), 1, atol=1e-5):
        raise ValueError("位姿矩阵旋转部分不属于 SO(3)")
    return matrix


def rotation_distance(a, b):
    """SO(3) angle in radians, robust to accepted feedback rounding.

    Validate before projecting: this only removes the small non-orthogonality
    already permitted by transform(), not malformed poses or actual rotations.
    Raw feedback is never mutated. NumPy only, also available in ROS Python.
    """
    rotations = []
    for pose in (a, b):
        raw = transform(pose)[:3, :3]
        u, _, vt = np.linalg.svd(raw)
        rotations.append(u @ vt)
    relative = rotations[0].T @ rotations[1]
    sine = .5*np.linalg.norm([relative[2, 1]-relative[1, 2],
                              relative[0, 2]-relative[2, 0],
                              relative[1, 0]-relative[0, 1]])
    cosine = np.clip((np.trace(relative)-1)/2, -1., 1.)
    return float(np.arctan2(sine, cosine))


def build_plan(path, arm_id="panda_1", segment_seconds=3.0, metadata=None):
    """Retain all planner knots and slow each quintic segment to fit limits."""
    if not math.isfinite(segment_seconds) or segment_seconds <= 0:
        raise ValueError("分段时间必须是正有限数")
    if not arm_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for c in arm_id):
        raise ValueError("arm_id 只能包含字母、数字和下划线")
    positions = [joints(q) for q in path]
    if len(positions) < 2:
        raise ValueError("轨迹至少需要起点和终点")
    waypoints = [{"time_s": 0.0, "positions_rad": positions[0].tolist()}]
    elapsed = 0.0
    for qa, qb in zip(positions[:-1], positions[1:]):
        delta = float(np.max(np.abs(qb - qa)))
        # Exact extrema of 10u^3 - 15u^4 + 6u^5, with a 5% margin.
        duration = max(segment_seconds, 1.05 * 1.875 * delta / MAX_VELOCITY,
                       1.05 * math.sqrt((10 / math.sqrt(3)) * delta / MAX_ACCELERATION))
        elapsed += duration
        waypoints.append({"time_s": elapsed, "positions_rad": qb.tolist()})
    result = {"schema": SCHEMA, "arm_id": arm_id,
              "joint_names": ["{}_joint{}".format(arm_id, i) for i in range(1, 8)],
              "waypoints": waypoints, "metadata": metadata or {}}
    validate_plan(result)
    return result


def validate_plan(plan):
    if plan.get("schema") != SCHEMA:
        raise ValueError("不是 visuo-franka-joints-v1 轨迹")
    arm_id = plan.get("arm_id")
    if not isinstance(arm_id, str) or not arm_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for c in arm_id):
        raise ValueError("轨迹 arm_id 无效")
    if plan.get("joint_names") != ["{}_joint{}".format(arm_id, i) for i in range(1, 8)]:
        raise ValueError("关节顺序必须是 arm_id_joint1 … arm_id_joint7")
    waypoints = plan["waypoints"]
    if len(waypoints) < 2:
        raise ValueError("轨迹至少需要两个点")
    times = np.asarray([p["time_s"] for p in waypoints], dtype=float)
    positions = np.asarray([joints(p["positions_rad"]) for p in waypoints])
    if not np.isfinite(times).all() or times[0] != 0 or np.any(np.diff(times) <= 0):
        raise ValueError("时间必须从 0 开始，有限且严格递增")
    durations = np.diff(times)[:, None]
    delta = np.abs(np.diff(positions, axis=0))
    if np.any(1.875 * delta / durations > MAX_VELOCITY + 1e-10):
        raise ValueError("五次插值峰值速度超过 0.12 rad/s")
    if np.any((10 / math.sqrt(3)) * delta / durations**2 > MAX_ACCELERATION + 1e-10):
        raise ValueError("五次插值峰值加速度超过 0.3 rad/s²")
    return times, positions


def sample(times, positions, elapsed):
    if not math.isfinite(elapsed):
        raise ValueError("采样时间必须有限")
    if elapsed <= times[0]:
        return positions[0].copy(), np.zeros(7)
    if elapsed >= times[-1]:
        return positions[-1].copy(), np.zeros(7)
    i = int(np.searchsorted(times, elapsed, side="right") - 1)
    duration = times[i + 1] - times[i]
    u = (elapsed - times[i]) / duration
    blend = 10*u**3 - 15*u**4 + 6*u**5
    blend_dot = (30*u**2 - 60*u**3 + 30*u**4) / duration
    delta = positions[i + 1] - positions[i]
    return positions[i] + blend * delta, blend_dot * delta
