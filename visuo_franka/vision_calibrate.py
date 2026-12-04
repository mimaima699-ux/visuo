#!/usr/bin/env python3
"""Offline eye-to-hand calibration: fixed color camera, board rigid on flange.

Conventions: T_A_B maps B to A; X=T_base_camera, Y=T_flange_board.
For each sample: X @ T_camera_board = T_base_flange @ Y.
No hardware connections; outputs are candidates pending independent validation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from vision_capture import matrix


def make_transform(rvec, xyz):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(rvec).as_matrix()
    t[:3, 3] = np.asarray(xyz).reshape(3)
    return t


def parameters(t):
    return np.r_[Rotation.from_matrix(t[:3, :3]).as_rotvec(), t[:3, 3]]


def object_grid(nx, ny, square_m):
    obj = np.zeros((nx*ny, 3), np.float32)
    obj[:, :2] = np.mgrid[:nx, :ny].T.reshape(-1, 2)*square_m
    return obj


def detect(gray, pattern):
    found, corners = cv2.findChessboardCornersSB(gray, pattern, cv2.CALIB_CB_NORMALIZE_IMAGE)
    method = 'SB'
    if not found:
        found, corners = cv2.findChessboardCorners(gray, pattern,
            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001))
        method = 'classic_subpixel'
    if not found:
        raise ValueError('未检测到完整棋盘')
    # Unmarked chessboards have a 180-degree ambiguity. This session stays upright;
    # anchor the order to image left. Arbitrary full rotations need a marked board.
    reversed_order = bool(corners[0, 0, 0] > corners[-1, 0, 0])
    if reversed_order:
        corners = corners[::-1].copy()
    return corners, method, reversed_order


def intrinsics(obj, corners, size):
    rms, k, dist, _, _ = cv2.calibrateCamera([obj]*len(corners), list(corners), size, None, None)
    return float(rms), k, dist


def board_poses(obj, corners, k, dist):
    poses, errors = [], []
    for c in corners:
        ok, rv, tv = cv2.solvePnP(obj, c, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError('solvePnP 失败')
        t = make_transform(rv.ravel(), tv.ravel())
        if np.min((obj @ t[:3, :3].T+t[:3, 3])[:, 2]) <= 0:
            raise ValueError('棋盘 PnP 在相机背后')
        proj, _ = cv2.projectPoints(obj, rv, tv, k, dist)
        errors.append(float(np.sqrt(np.mean(np.sum((proj-c)**2, axis=2)))))
        poses.append(t)
    return np.array(poses), errors


def handeye(g, c, method=cv2.CALIB_HAND_EYE_PARK):
    # OpenCV eye-in-hand routine adapted to eye-to-hand by inverting robot poses.
    gi = np.linalg.inv(g)
    r, t = cv2.calibrateHandEye(gi[:, :3, :3], gi[:, :3, 3],
                               c[:, :3, :3], c[:, :3, 3], method=method)
    x = np.eye(4)
    x[:3, :3], x[:3, 3] = r, t.ravel()
    matrix(x)
    ys = gi @ x @ c
    y = np.eye(4)
    y[:3, :3] = Rotation.from_matrix(ys[:, :3, :3]).mean().as_matrix()
    y[:3, 3] = ys[:, :3, 3].mean(axis=0)
    return x, y


def pixel_residuals(values, g, obj, corners, k, dist):
    x, y = make_transform(values[:3], values[3:6]), make_transform(values[6:9], values[9:12])
    camera_boards = np.linalg.inv(x) @ g @ y
    residuals = []
    for c, observed in zip(camera_boards, corners):
        rv = Rotation.from_matrix(c[:3, :3]).as_rotvec()
        proj, _ = cv2.projectPoints(obj, rv, c[:3, 3], k, dist)
        residuals.append((proj-observed).ravel())
    return np.concatenate(residuals)


def refine(x, y, g, obj, corners, k, dist):
    fit = least_squares(pixel_residuals, np.r_[parameters(x), parameters(y)],
        args=(g, obj, corners, k, dist), loss='soft_l1', f_scale=0.5,
        diff_step=1e-4, max_nfev=250, xtol=1e-11, ftol=1e-11, gtol=1e-9)
    # OpenCV preserves float32 object input dtype; use float64 for accurate numeric Jacobian.
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError('外参联合优化未收敛：'+fit.message)
    return make_transform(fit.x[:3], fit.x[3:6]), make_transform(fit.x[6:9], fit.x[9:12]), dict(
        success=bool(fit.success), evaluations=fit.nfev, message=fit.message,
        loss='soft_l1', f_scale_px=0.5)


def statistics(values):
    a = np.asarray(values)
    return dict(median=float(np.median(a)), rms=float(np.sqrt(np.mean(a*a))),
                max=float(np.max(a)), p95=float(np.percentile(a, 95)))


def evaluate(x, y, g, c, obj, corners, k, dist):
    errors = pixel_residuals(np.r_[parameters(x), parameters(y)], g, obj, corners, k, dist).reshape(len(g), -1, 2)
    per_view = np.sqrt(np.mean(np.sum(errors**2, axis=2), axis=1))
    inferred_y = np.linalg.inv(g) @ x @ c
    delta = np.linalg.inv(y) @ inferred_y
    xyz = np.linalg.norm(delta[:, :3, 3], axis=1)*1000
    angles = np.rad2deg(Rotation.from_matrix(delta[:, :3, :3]).magnitude())
    return dict(constrained_reprojection_rms_px=statistics(per_view),
                board_mount_translation_residual_mm=statistics(xyz),
                board_mount_rotation_residual_deg=statistics(angles),
                per_view=[dict(reprojection_rms_px=float(p), translation_residual_mm=float(t),
                               rotation_residual_deg=float(r)) for p, t, r in zip(per_view, xyz, angles)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--nx', type=int, default=11)
    p.add_argument('--ny', type=int, default=8)
    p.add_argument('--square-mm', type=float, required=True)
    p.add_argument('--fixed-camera-board-on-robot-confirmed', action='store_true', required=True)
    args = p.parse_args()
    if min(args.nx, args.ny) < 3 or args.square_mm <= 0:
        p.error('无效的棋盘参数')
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(4)
    session = json.loads((args.session/'session.json').read_text())
    samples = [json.loads(line) for line in (args.session/'samples.jsonl').read_text().splitlines()]
    obj = object_grid(args.nx, args.ny, args.square_mm/1000)
    corners, g, used, detection, hashes = [], [], [], [], {}
    size = None
    for s in samples:
        if not s.get('usable_for_robot_calibration') or s['robot'] is None:
            raise ValueError('样本没有对应机器人标定位姿')
        path = args.session/s['image']
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError('无法读取 '+str(path))
        if size is not None and size != gray.shape[::-1]:
            raise ValueError('图片分辨率不一致')
        size = gray.shape[::-1]
        c, method, reverse = detect(gray, (args.nx, args.ny))
        corners.append(c)
        g.append(matrix(s['robot']['O_T_F']))
        used.append(s['index'])
        detection.append(dict(index=s['index'], method=method, reversed_to_image_left=reverse))
        hashes[s['image']] = hashlib.sha256(path.read_bytes()).hexdigest()
    corners, g = np.array(corners), np.array(g)
    if len(g) < 12:
        raise ValueError('至少需要 12 组样本以执行独立留出检查')
    np.savez(str(args.output/'observations.npz'), object_points=obj, image_points=corners,
             T_base_flange=g, indices=used)
    # Remove repeated robot poses before fitting, to avoid overweighting identical views.
    distinct = []
    for i in range(len(g)):
        if not any(np.linalg.norm(g[i, :3, 3]-g[j, :3, 3]) < 0.002 and
                   (Rotation.from_matrix(g[i, :3, :3]).inv()*Rotation.from_matrix(g[j, :3, :3])).magnitude() < np.deg2rad(1)
                   for j in distinct):
            distinct.append(i)
    distinct = np.array(distinct, dtype=int)
    train, test = distinct[np.arange(len(distinct)) % 5 != 2], distinct[np.arange(len(distinct)) % 5 == 2]
    # Both intrinsics and hand-eye fit use training images only for this check.
    _, kt, dt = intrinsics(obj, corners[train], size)
    ct, _ = board_poses(obj, corners, kt, dt)
    xt, yt = handeye(g[train], ct[train])
    obj64 = obj.astype(np.float64)
    # Keep image observations float64 too, avoiding finite-difference quantization.
    corners64 = corners.astype(np.float64)
    xt, yt, _ = refine(xt, yt, g[train], obj64, corners64[train], kt, dt)
    validation = evaluate(xt, yt, g[test], ct[test], obj64, corners64[test], kt, dt)
    validation.update(training_indices=[used[i] for i in train], held_out_indices=[used[i] for i in test],
                      intrinsics_fitted_on_training_only=True,
                      note='same-session held-out check, not independent metrology')
    rms, k, dist = intrinsics(obj, corners[distinct], size)
    c, pnp_errors = board_poses(obj, corners, k, dist)
    methods = {}
    for name, method in [('PARK', cv2.CALIB_HAND_EYE_PARK), ('TSAI', cv2.CALIB_HAND_EYE_TSAI),
                         ('HORAUD', cv2.CALIB_HAND_EYE_HORAUD)]:
        x0, y0 = handeye(g[distinct], c[distinct], method)
        methods[name] = dict(T_base_camera=x0.tolist(),
                            residuals=evaluate(x0, y0, g, c, obj64, corners64, k, dist))
    x, y = handeye(g[distinct], c[distinct])
    x, y, convergence = refine(x, y, g[distinct], obj64, corners64[distinct], k, dist)
    metrics = evaluate(x, y, g, c, obj64, corners64, k, dist)
    # A candidate remains explicitly unverified even if the internal fit is small.
    data = dict(schema='visuo-eye-to-hand-calibration-v1', status='candidate_pending_independent_validation',
        verified=False, executable=False, source_session=str(args.session.resolve()),
        camera_serial=session['camera']['serial'], arm_id=session['args']['arm_id'],
        layout='fixed_camera_board_rigid_on_robot', layout_confirmed_by_user=True,
        board=dict(label_user='GPO00-15-12x9', squares=[args.nx+1, args.ny+1],
                   inner_corners=[args.nx, args.ny], square_size_m=args.square_mm/1000,
                   size_source='user_supplied_nominal_specification_not_independently_measured',
                   origin='first inner corner after left-to-right image ordering',
                   axes='X across 11 inner corners; Y across 8 rows; Z right handed',
                   ordering_limit='requires consistent upright views; unmarked board has 180 degree ambiguity'),
        transform_convention='T_A_B maps B to A; translation meters; matrices row-major',
        equation='T_base_camera @ T_camera_board_i = T_base_flange_i @ T_flange_board',
        T_base_camera=x.tolist(), T_camera_base=np.linalg.inv(x).tolist(),
        T_flange_board=y.tolist(),
        T_EE_board=(np.linalg.inv(matrix(samples[0]['robot']['F_T_EE'])) @ y).tolist(),
        intrinsics=dict(image_size=list(size), camera_matrix=k.tolist(), dist_coeffs=dist.ravel().tolist(),
                        distortion_model='opencv_brown_conrady_5', rms_px=rms,
                        source='chessboard_fit_not_sdk_inverse_brown_coefficients'),
        sample_count=len(used), fit_sample_count=len(distinct), used_indices=used,
        fit_indices=[used[i] for i in distinct], pnp_reprojection_rms_px=pnp_errors,
        per_view_metrics_indices=used, metrics=metrics, held_out_validation=validation,
        initialization_methods=methods, refinement=convergence, corner_detection=detection,
        max_nearest_sync_delta_ms=max(s['robot']['nearest_delta_ms'] for s in samples),
        source_image_sha256=hashes,
        limits=['No independent base-frame ground truth or measured target used.',
                'Nominal square size controls metric scale.',
                'Color optical frame only; resolution, focus and mounting must remain unchanged.',
                'Same-session consistency cannot establish absolute positioning accuracy.'])
    (args.output/'calibration_candidate.json').write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    np.savez(str(args.output/'calibration_candidate.npz'), T_base_camera=x, T_camera_base=np.linalg.inv(x),
             T_flange_board=y, camera_matrix=k, dist_coeffs=dist)
    print(json.dumps(dict(output=str(args.output), sample_count=len(used), distinct_fit_count=len(distinct),
        intrinsics_rms_px=rms, metrics={k:v for k,v in metrics.items() if k!='per_view'},
        held_out={k:v for k,v in validation.items() if k!='per_view'},
        T_base_camera=x.tolist()), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
