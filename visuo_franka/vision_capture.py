#!/usr/bin/env python3
"""RealSense color snapshots with audited, timestamp-interpolated Franka poses.

Host camera SDK + read-only ROS subprocess (normally in the existing container).
No robot publishers, services or action clients are created.
"""
import argparse
from collections import deque
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def matrix(values):
    a = np.asarray(values, dtype=float)
    if a.shape == (16,):
        a = a.reshape(4, 4).T  # libfranka column-major
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError('无效的机器人变换矩阵')
    if (not np.allclose(a[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(a[:3, :3]), 1, atol=1e-4)):
        raise ValueError('机器人变换不属于 SE(3)')
    return a


def match_pose(states, target_ns, max_delta_ms=50, max_gap_ms=100,
               stationary_window_s=0.4, max_translation_m=0.0005,
               max_rotation_deg=0.3):
    """Require bracketing, common epoch clocks, unchanged tool, and static window."""
    if len(states) < 2:
        raise ValueError('等待机器人状态')
    stamps = np.array([s['ros_stamp_ns'] for s in states], dtype=np.int64)
    if np.any(np.diff(stamps) <= 0):
        raise ValueError('机器人时间戳重复或倒退')
    right = int(np.searchsorted(stamps, target_ns, side='right'))
    if right == 0 or right == len(states):
        raise ValueError('没有包围图像时刻的机器人状态')
    left = right-1
    before, after = states[left], states[right]
    gap_ms = (int(stamps[right])-int(stamps[left]))/1e6
    nearest_ms = min(target_ns-int(stamps[left]), int(stamps[right])-target_ns)/1e6
    if gap_ms > max_gap_ms or nearest_ms > max_delta_ms:
        raise ValueError('对齐超差：最近 {:.1f} ms，状态间隔 {:.1f} ms'.format(nearest_ms, gap_ms))
    half = int(stationary_window_s*1e9/2)
    lo = int(np.searchsorted(stamps, target_ns-half, side='right'))-1
    hi = int(np.searchsorted(stamps, target_ns+half, side='left'))
    if lo < 0 or hi >= len(states):
        raise ValueError('等待完整静止窗口')
    window = states[lo:hi+1]
    if np.max(np.diff(stamps[lo:hi+1]))/1e6 > max_gap_ms:
        raise ValueError('静止窗口内机器人反馈中断')
    tool = matrix(before['F_T_EE'])
    poses = [matrix(s['O_T_EE']) for s in window]
    for s in window:
        if s['current_errors']:
            raise ValueError('机器人报告错误：'+str(s['current_errors']))
        if not np.allclose(matrix(s['F_T_EE']), tool, atol=1e-7):
            raise ValueError('采样期间工具变换改变')
        # Source stamps and source reception must share the host's Unix clock.
        age_ms = (s['source_receive_unix_ns']-s['ros_stamp_ns'])/1e6
        if not -20 <= age_ms <= 250:
            raise ValueError('ROS 时间与主机时间不同步，或状态传输延迟过大')
    xyz = np.array([p[:3, 3] for p in poses])
    spread = float(np.max(np.linalg.norm(xyz[:, None]-xyz[None, :], axis=2)))
    rot = Rotation.from_matrix(np.array([p[:3, :3] for p in poses]))
    # Pairwise bound independent of the first orientation.
    turn = max(float(np.max((r.inv()*rot).magnitude())) for r in rot)
    if spread > max_translation_m or math.degrees(turn) > max_rotation_deg:
        raise ValueError('机械臂未静止：位移范围 {:.3f} mm，转角 {:.3f} deg'.format(spread*1000, math.degrees(turn)))
    a, b = matrix(before['O_T_EE']), matrix(after['O_T_EE'])
    alpha = (target_ns-int(stamps[left]))/(int(stamps[right])-int(stamps[left]))
    out = np.eye(4)
    out[:3, 3] = (1-alpha)*a[:3, 3]+alpha*b[:3, 3]
    out[:3, :3] = Slerp([0, 1], Rotation.from_matrix(np.array([a[:3, :3], b[:3, :3]])))(alpha).as_matrix()
    return dict(O_T_EE=out.tolist(), F_T_EE=tool.tolist(),
                O_T_F=(out @ np.linalg.inv(tool)).tolist(),
                pose_xyz_xyzw=np.r_[out[:3, 3], Rotation.from_matrix(out[:3, :3]).as_quat()].tolist(),
                q_rad=((1-alpha)*np.array(before['q_rad'])+alpha*np.array(after['q_rad'])).tolist(),
                method='linear_translation_slerp_rotation', alpha=float(alpha),
                before_ros_stamp_ns=int(stamps[left]), after_ros_stamp_ns=int(stamps[right]),
                nearest_delta_ms=nearest_ms, bracket_gap_ms=gap_ms,
                stationary_translation_range_m=spread, stationary_rotation_range_deg=math.degrees(turn),
                raw_before=before, raw_after=after)


class RobotStream:
    def __init__(self, args, run_dir):
        self.states = deque(maxlen=5000)
        self.lock = threading.Lock()
        self.failure = None
        self.stopping = False
        script = Path(__file__).with_name('vision_robot_stream.py')
        if args.ros_source == 'local':
            command = [sys.executable, str(script)]
        else:
            command = (['sudo', '-n'] if args.sudo_docker else []) + [
                'docker', 'exec', '-i', args.container, '/ros_entrypoint.sh',
                'python3', '/workspace/visuo_franka/vision_robot_stream.py']
        command += ['--arm-id', args.arm_id]
        if args.topic:
            command += ['--topic', args.topic]
        self.log = (run_dir/'robot_states.jsonl').open('x', encoding='utf-8')
        self.process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        try:
            for line in self.process.stdout:
                if not line.startswith('{'):
                    continue
                s = json.loads(line)
                s['host_receive_unix_ns'] = time.time_ns()
                s['host_receive_monotonic_ns'] = time.monotonic_ns()
                matrix(s['O_T_EE'])
                matrix(s['F_T_EE'])
                with self.lock:
                    if self.states and s['ros_stamp_ns'] <= self.states[-1]['ros_stamp_ns']:
                        raise ValueError('ROS 时间重复/倒退，请重启本次采集')
                    self.states.append(s)
                self.log.write(json.dumps(s, allow_nan=False)+'\n')
                self.log.flush()
            if not self.stopping:
                self.failure = 'ROS 状态读取进程已退出，请检查现有机器人接口'
        except Exception as exc:
            self.failure = str(exc)

    def align(self, target_ns, args):
        deadline = time.monotonic()+args.sync_wait_s
        while True:
            if self.failure:
                raise ValueError(self.failure)
            with self.lock:
                states = list(self.states)
            try:
                return match_pose(states, target_ns, args.max_delta_ms, args.max_gap_ms,
                                  args.stationary_window_s)
            except ValueError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.01)

    def close(self):
        self.stopping = True
        self.process.terminate()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.thread.join(timeout=3)
        if not self.thread.is_alive():
            self.log.close()


def camera_open(args):
    import pyrealsense2 as rs
    context = rs.context()
    devices = list(context.query_devices())
    inventory = [dict(name=d.get_info(rs.camera_info.name), serial=d.get_info(rs.camera_info.serial_number)) for d in devices]
    print('RealSense: '+json.dumps(inventory, ensure_ascii=False), flush=True)
    devices = [d for d in devices if d.get_info(rs.camera_info.serial_number) == args.serial] if args.serial else devices
    if len(devices) != 1:
        raise RuntimeError('需要唯一 RealSense；多台时使用 --serial 指定，未检测到时检查 USB/设备权限')
    device = devices[0]
    for sensor in device.query_sensors():
        if sensor.supports(rs.option.global_time_enabled):
            sensor.set_option(rs.option.global_time_enabled, 1)
        if sensor.supports(rs.option.frames_queue_size):
            sensor.set_option(rs.option.frames_queue_size, 1)
    pipeline = rs.pipeline(context)
    config = rs.config()
    config.enable_device(device.get_info(rs.camera_info.serial_number))
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    profile = pipeline.start(config)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    info = dict(name=device.get_info(rs.camera_info.name), serial=device.get_info(rs.camera_info.serial_number),
                firmware=device.get_info(rs.camera_info.firmware_version),
                width=intr.width, height=intr.height, fx=intr.fx, fy=intr.fy,
                ppx=intr.ppx, ppy=intr.ppy, distortion_model=str(intr.model), coeffs=list(intr.coeffs),
                K=[[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]],
                intrinsics_source='factory_sdk_not_new_calibration', fps=args.fps, stream='color_bgr8')
    return rs, pipeline, info


def frame_time(rs, frame):
    received_ns, monotonic_ns = time.time_ns(), time.monotonic_ns()
    domain = frame.get_frame_timestamp_domain()
    if domain not in (rs.timestamp_domain.global_time, rs.timestamp_domain.system_time):
        raise ValueError('相机还在硬件时钟域，等待 global_time 收敛')
    timestamp_ms = frame.get_timestamp()
    stamp_ns = int(round(timestamp_ms*1e6))
    age_ms = (received_ns-stamp_ns)/1e6
    if not -20 <= age_ms <= 250:
        raise ValueError('相机帧延迟或时钟异常 {:.1f} ms'.format(age_ms))
    metadata = {}
    for name in ['frame_timestamp', 'sensor_timestamp', 'backend_timestamp', 'time_of_arrival', 'actual_exposure']:
        key = getattr(rs.frame_metadata_value, name, None)
        if key is not None and frame.supports_frame_metadata(key):
            metadata[name] = frame.get_frame_metadata(key)
    return dict(timestamp_unix_ns=stamp_ns, sdk_timestamp_ms=timestamp_ms,
                timestamp_domain=str(domain), received_unix_ns=received_ns,
                received_monotonic_ns=monotonic_ns, receive_age_ms=age_ms,
                frame_number=frame.get_frame_number(), sdk_metadata_raw=metadata,
                utc=datetime.fromtimestamp(stamp_ns/1e9, tz=timezone.utc).isoformat())


class Dataset:
    def __init__(self, run_dir):
        self.root = run_dir
        (run_dir/'image_ref').mkdir()
        (run_dir/'samples').mkdir()
        self.pose = (run_dir/'pose.csv').open('x', newline='')
        self.raw = (run_dir/'o_t_ee_raw.csv').open('x', newline='')
        self.index = (run_dir/'samples.jsonl').open('x', encoding='utf-8')
        self.count = 0

    def save(self, image, timing, aligned):
        import cv2
        idx = self.count
        image_path = self.root/'image_ref'/('{}.png'.format(idx))
        sample_path = self.root/'samples'/('{:06d}.json'.format(idx))
        data = dict(schema='visuo-vision-calibration-sample-v1', index=idx,
                    image='image_ref/'+image_path.name, camera=timing, robot=aligned,
                    usable_for_robot_calibration=aligned is not None,
                    transform_convention='T_A_B maps B to A; matrices row-major; translation meters',
                    sync_type='software_global_time_to_ros_epoch_not_hardware_trigger')
        # Encode first; commit sample metadata only after the original image is on disk.
        if not cv2.imwrite(str(image_path), image):
            raise RuntimeError('图像写入失败')
        sample_path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n', encoding='utf-8')
        if aligned is not None:
            csv.writer(self.pose).writerow(aligned['pose_xyz_xyzw'])
            csv.writer(self.raw).writerow(np.asarray(aligned['O_T_EE']).T.ravel().tolist())
        self.index.write(json.dumps(data, ensure_ascii=False, allow_nan=False)+'\n')
        for stream in (self.pose, self.raw, self.index):
            stream.flush()
            os.fsync(stream.fileno())
        self.count += 1

    def close(self):
        for s in (self.pose, self.raw, self.index):
            s.close()


def preview_closed(cv2, name):
    """GTK3 returns -1 for unsupported VISIBLE even for an open window."""
    try:
        visible = cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE)
        if visible >= 0:
            return visible == 0
        # GTK supports AUTOSIZE (0 for WINDOW_NORMAL, 1 for AUTOSIZE).
        # A destroyed GTK window raises cv2.error instead.
        return cv2.getWindowProperty(name, cv2.WND_PROP_AUTOSIZE) < 0
    except cv2.error:
        return True


def parser():
    p = argparse.ArgumentParser(description='D455 实时预览、带时间戳拍照、只读同步机器人位姿')
    p.add_argument('--serial', default='', help='默认自动选择唯一 RealSense；多台时指定 SDK 序列号')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=int, choices=[6, 15, 30], default=30)
    p.add_argument('--arm-id', default='panda_2')
    p.add_argument('--topic')
    p.add_argument('--ros-source', choices=['docker', 'local'], default='docker')
    p.add_argument('--container', default='calibration-tactile-panda_2')
    p.add_argument('--sudo-docker', action='store_true')
    p.add_argument('--camera-only', action='store_true', help='仅检查相机，数据明确标记不可用于机器人标定')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--interval', type=float, default=0, help='自动保存间隔秒；0 为手动按键')
    p.add_argument('--max-samples', type=int, default=0)
    p.add_argument('--duration', type=float, default=0, help='采集总秒数，0 不限')
    p.add_argument('--max-delta-ms', type=float, default=50)
    p.add_argument('--max-gap-ms', type=float, default=100)
    p.add_argument('--stationary-window-s', type=float, default=0.4)
    p.add_argument('--sync-wait-s', type=float, default=0.7)
    p.add_argument('--output', type=Path, help='本次新目录，不覆盖旧数据')
    return p


def main():
    p = parser()
    args = p.parse_args()
    if (min(args.width, args.height, args.max_delta_ms, args.max_gap_ms, args.stationary_window_s, args.sync_wait_s) <= 0
            or min(args.interval, args.duration, args.max_samples) < 0):
        p.error('尺寸和同步参数须大于 0；间隔、时长、数量不能为负')
    if args.headless and args.interval <= 0:
        p.error('--headless 需要 --interval 指定自动保存间隔')
    if not args.headless and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        p.error('没有图形会话；请在本机桌面终端运行，或用 --headless --interval 2')
    import cv2
    run_dir = args.output or Path(__file__).resolve().parents[1]/'calibration_handoff_20261017/results'/(
        'vision_calibration_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    run_dir.mkdir(parents=True, exist_ok=False)
    pipeline = robot = dataset = None
    reason = 'completed'
    try:
        rs, pipeline, info = camera_open(args)
        config = dict(schema='visuo-vision-calibration-session-v1', camera=info,
                      args={k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
                      arm_topic=args.topic or '/{}/franka_state_controller/franka_states'.format(args.arm_id),
                      created_unix_ns=time.time_ns(),
                      time_note='SDK global_time/system_time mapped to host Unix; ROS must share epoch. Software sync only.',
                      pose_note='O_T_EE = T_base_EE; O_T_F = O_T_EE @ inverse(F_T_EE). No extrinsics solved.')
        (run_dir/'session.json').write_text(json.dumps(config, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        dataset = Dataset(run_dir)
        if not args.camera_only:
            robot = RobotStream(args, run_dir)
        print('输出目录：'+str(run_dir), flush=True)
        print('空格 / s / q：保存当前帧；e / Esc：结束；a：切换自动保存（2秒）。', flush=True)
        start = time.monotonic()
        due = start+2  # allow global timestamp conversion and robot history to settle
        interval = args.interval
        last_frame_ns = None
        previous_age = None
        status = 'Warming up'
        window_name = 'D455 calibration capture'
        if not args.headless:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, min(args.width, 1280), min(args.height, 720))
        while True:
            if args.duration and time.monotonic()-start >= args.duration:
                reason = 'duration_reached'
                break
            frames = pipeline.wait_for_frames(5000)
            frame = frames.get_color_frame()
            if not frame:
                continue
            try:
                timing = frame_time(rs, frame)
                if last_frame_ns is not None and timing['timestamp_unix_ns'] <= last_frame_ns:
                    raise RuntimeError('相机时间戳倒退，请重启本次采集')
                last_frame_ns = timing['timestamp_unix_ns']
                # Detect host clock steps via wall-vs-monotonic offset, never silently rebase.
                offset = timing['received_unix_ns']-timing['received_monotonic_ns']
                if previous_age is not None and abs(offset-previous_age) > 20_000_000:
                    raise RuntimeError('主机系统时间跳变超过 20ms，请重新采集')
                previous_age = offset
            except ValueError as exc:
                status = str(exc)
                timing = None
            image = np.asanyarray(frame.get_data()).copy()
            key = -1
            if not args.headless:
                display = image.copy()
                ready = 'camera only' if robot is None else ('ROS ERROR' if robot.failure else 'ROS samples '+str(len(robot.states)))
                cv2.putText(display, 'Saved: {} | {} | {} | SPACE save, E exit'.format(dataset.count, ready, 'AUTO' if interval else 'MANUAL'),
                            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xff
                if preview_closed(cv2, window_name):
                    reason = 'preview_window_closed'
                    break
            if key in (27, ord('e')):
                reason = 'user_exit_key'
                break
            if key == ord('a'):
                interval = 0 if interval else 2
                due = time.monotonic()+interval
            auto_due = interval > 0 and time.monotonic() >= due
            if key not in (32, ord('s'), ord('q')) and not auto_due:
                if robot and robot.failure:
                    raise RuntimeError(robot.failure)
                continue
            due = time.monotonic()+max(interval, 0.2)
            if timing is None:
                print('未保存：'+status, flush=True)
                continue
            try:
                aligned = robot.align(timing['timestamp_unix_ns'], args) if robot else None
            except ValueError as exc:
                print('未保存：'+str(exc), flush=True)
                continue
            dataset.save(image, timing, aligned)
            print('已保存 {}；图像-最近机器人状态 {:.2f} ms'.format(
                dataset.count-1, aligned['nearest_delta_ms']) if aligned else '已保存相机测试帧（无机器人位姿）', flush=True)
            if args.max_samples and dataset.count >= args.max_samples:
                reason = 'max_samples_reached'
                break
    except KeyboardInterrupt:
        reason = 'interrupted'
    except Exception as exc:
        reason = str(exc)
        raise
    finally:
        if robot:
            robot.close()
        if pipeline:
            pipeline.stop()
        if dataset:
            dataset.close()
        if not args.headless:
            cv2.destroyAllWindows()
        (run_dir/'summary.json').write_text(json.dumps(dict(saved_samples=dataset.count if dataset else 0,
            reason=reason, camera_only=args.camera_only, ended_unix_ns=time.time_ns()), ensure_ascii=False, indent=2)+'\n')
        print('采集结束（{}，保存 {} 组）：{}'.format(reason, dataset.count if dataset else 0, run_dir), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('采集失败：'+str(exc), file=sys.stderr)
        sys.exit(2)
