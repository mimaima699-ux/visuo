#!/usr/bin/env python3
"""Align a detected tool point in camera coordinates to the robot EE path."""
import argparse
import csv
import json

import numpy as np


def read_track(filename):
    with open(filename, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"timestamp_s", "x_m", "y_m", "z_m"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{filename} 须包含 {sorted(required)}")
        data = np.asarray([[float(row[key]) for key in ("timestamp_s", "x_m", "y_m", "z_m")]
                           for row in reader], dtype=float)
    if data.ndim != 2 or data.shape[0] < 3 or data.shape[1] != 4 or not np.isfinite(data).all():
        raise ValueError(f"{filename} 至少需要 3 行有限数值")
    data = data[np.argsort(data[:, 0])]
    if np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError(f"{filename} 时间戳重复")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", required=True, help="record_pose.py 或 run_trial.py 的 robot_ee.csv")
    parser.add_argument("--vision", required=True, help="视觉工具点轨迹 CSV；同一工具点，单位米")
    parser.add_argument("--output", required=True, help="结果 JSON 文件")
    parser.add_argument("--vision-time-offset-s", type=float, default=0.0,
                        help="加到视觉 timestamp_s 后与机器人电脑时钟对齐")
    parser.add_argument("--max-gap-s", type=float, default=0.1)
    args = parser.parse_args()
    robot = read_track(args.robot)
    vision = read_track(args.vision)
    if args.max_gap_s <= 0:
        parser.error("--max-gap-s 必须大于 0")
    vt = vision[:, 0] + args.vision_time_offset_s
    # Require a nearby robot sample on both sides of each interpolated vision timestamp.
    idx = np.searchsorted(robot[:, 0], vt)
    valid = (idx > 0) & (idx < len(robot))
    clipped = np.clip(idx, 1, len(robot) - 1)
    valid &= (vt - robot[clipped - 1, 0] <= args.max_gap_s)
    valid &= (robot[clipped, 0] - vt <= args.max_gap_s)
    if valid.sum() < 3:
        raise ValueError("有效同步样本不足 3 组；检查同机时钟、偏移量与采样率")
    x = vision[valid, 1:4]
    y = np.column_stack([np.interp(vt[valid], robot[:, 0], robot[:, col]) for col in (1, 2, 3)])
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    u, s, vh = np.linalg.svd((x - x_mean).T @ (y - y_mean))
    if s[1] < 1e-8:
        raise ValueError("轨迹几乎共线，无法稳定估计 3D 刚体变换；增加空间方向变化")
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vh)
    r = vh.T @ correction @ u.T
    t = y_mean - r @ x_mean
    predicted = (r @ x.T).T + t
    errors = np.linalg.norm(predicted - y, axis=1)
    result = {
        "definition": "p_base = R_cam_to_base @ p_camera + t_cam_to_base",
        "R_cam_to_base": r.tolist(), "t_cam_to_base_m": t.tolist(),
        "matched_samples": int(valid.sum()),
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
        "median_error_m": float(np.median(errors)),
        "max_error_m": float(errors.max()),
        "vision_time_offset_s": args.vision_time_offset_s,
    }
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
