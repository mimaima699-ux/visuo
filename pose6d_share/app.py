from __future__ import annotations

import queue
import threading
import time
import tkinter as tk
from datetime import datetime
import json
import argparse
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
import pyrealsense2 as rs
import torch
from PIL import Image, ImageTk
from ultralytics import YOLO

from pose_estimation import Open3DPoseEstimator, PoseEstimate, euler_xyz_degrees
from robot_export import RobotPoseWriter


ROOT = Path(__file__).resolve().parent
MODELS = {
    "ft32_l": ROOT.parent / "ft32_l.pt",
    "ft1201_strong": ROOT / "models" / "ft1201_strong.pt",
}
CADS = {
    "下部主片": ROOT / "models" / "cad" / "zhu_pian.obj",
}
SAVE_ROOT = ROOT / "captures"
COLOR = (1280, 720, 30)
DEPTH = (1280, 720, 30)
TRACK_MATCH_DISTANCE_PX = 160.0


def match_track_id(
    centroid: tuple[float, float],
    tracks: dict[int, dict],
    candidates: set[int],
) -> int | None:
    if not candidates:
        return None
    track_id = min(
        candidates,
        key=lambda candidate: np.hypot(
            tracks[candidate]["centroid"][0] - centroid[0],
            tracks[candidate]["centroid"][1] - centroid[1],
        ),
    )
    distance = np.hypot(
        tracks[track_id]["centroid"][0] - centroid[0],
        tracks[track_id]["centroid"][1] - centroid[1],
    )
    return track_id if distance <= TRACK_MATCH_DISTANCE_PX else None


class TestApp(tk.Tk):
    def __init__(self, robot_output=None) -> None:
        super().__init__()
        self.title("下部主片多目标 6D 位姿系统")
        self.geometry("1280x900")
        self.minsize(900, 650)

        self.events: queue.Queue = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.camera_event = threading.Event()
        self.capture_event = threading.Event()
        self.conf_lock = threading.Lock()
        self.conf = 0.15
        self.model_lock = threading.Lock()
        self.requested_model = "ft32_l"
        self.cad_lock = threading.Lock()
        self.requested_cad = "下部主片"
        self.robot_writer = RobotPoseWriter(robot_output or ROOT / 'runtime' / 'visual_latest.json', CADS[self.requested_cad])
        self.robot_writer.publish('starting')
        self.capture_dir: Path | None = None
        self.saved = 0
        self.preview: ImageTk.PhotoImage | None = None

        bar = ttk.Frame(self, padding=10)
        bar.pack(fill=tk.X)
        ttk.Label(bar, text="模型").pack(side=tk.LEFT)
        self.model_var = tk.StringVar(value=self.requested_model)
        self.model_select = ttk.Combobox(
            bar, textvariable=self.model_var, values=tuple(MODELS), state="readonly", width=16
        )
        self.model_select.pack(side=tk.LEFT, padx=(4, 10))
        self.model_select.bind("<<ComboboxSelected>>", self.select_model)
        ttk.Label(bar, text="CAD").pack(side=tk.LEFT)
        self.cad_var = tk.StringVar(value=self.requested_cad)
        self.cad_select = ttk.Combobox(
            bar, textvariable=self.cad_var, values=tuple(CADS), state="readonly", width=12
        )
        self.cad_select.pack(side=tk.LEFT, padx=(4, 10))
        self.cad_select.bind("<<ComboboxSelected>>", self.select_cad)
        ttk.Label(bar, text="置信度").pack(side=tk.LEFT, padx=(14, 4))
        self.conf_var = tk.StringVar(value="0.15")
        ttk.Entry(bar, textvariable=self.conf_var, width=6).pack(side=tk.LEFT)
        ttk.Button(bar, text="应用", command=self.apply_conf).pack(side=tk.LEFT, padx=4)
        self.camera_button = ttk.Button(
            bar, text="打开摄像头", command=self.toggle_camera
        )
        self.camera_button.pack(side=tk.LEFT, padx=(14, 0))
        self.capture_button = ttk.Button(
            bar, text="开始连续拍摄（空格）", command=self.toggle_capture, state=tk.DISABLED
        )
        self.capture_button.pack(side=tk.LEFT, padx=(8, 14))
        self.status = tk.StringVar(value="正在加载 ft32_l，摄像头尚未打开")
        ttk.Label(bar, textvariable=self.status).pack(side=tk.LEFT)

        pose_bar = ttk.LabelFrame(self, text="相机坐标系 6D 位姿", padding=(10, 6))
        pose_bar.pack(fill=tk.X, padx=10, pady=(0, 8))
        pose_output_frame = ttk.Frame(pose_bar)
        pose_output_frame.pack(fill=tk.X)
        self.pose_output = tk.Text(
            pose_output_frame,
            height=8,
            wrap=tk.NONE,
            font=("Consolas", 10),
            state=tk.DISABLED,
        )
        pose_scroll_y = ttk.Scrollbar(
            pose_output_frame, orient=tk.VERTICAL, command=self.pose_output.yview
        )
        pose_scroll_x = ttk.Scrollbar(
            pose_output_frame, orient=tk.HORIZONTAL, command=self.pose_output.xview
        )
        self.pose_output.configure(
            yscrollcommand=pose_scroll_y.set,
            xscrollcommand=pose_scroll_x.set,
        )
        self.pose_output.grid(row=0, column=0, sticky="nsew")
        pose_scroll_y.grid(row=0, column=1, sticky="ns")
        pose_scroll_x.grid(row=1, column=0, sticky="ew")
        pose_output_frame.columnconfigure(0, weight=1)
        self.set_pose_output("等待检测目标", "T_camera_object：--")

        self.view = ttk.Label(
            self,
            anchor="center",
            text="点击“打开摄像头”开始实时识别",
            background="#202428",
            foreground="white",
        )
        self.view.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.bind_all("<space>", self.toggle_capture)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(25, self.poll)
        self.worker = threading.Thread(target=self.run, daemon=False)
        self.worker.start()

    def select_model(self, _event=None) -> None:
        selected = self.model_var.get()
        with self.model_lock:
            self.requested_model = selected
        self.status.set(f"正在切换模型：{selected}")

    def select_cad(self, _event=None) -> None:
        selected = self.cad_var.get()
        with self.cad_lock:
            self.requested_cad = selected
        self.status.set(f"正在切换 CAD：{selected}")

    def apply_conf(self) -> None:
        try:
            value = float(self.conf_var.get())
            if not 0.0 <= value < 1.0:
                raise ValueError
        except ValueError:
            self.status.set("置信度必须是 0 到 1 之间的数字")
            return
        with self.conf_lock:
            self.conf = value
        self.status.set(f"已应用置信度阈值：{value:.2f}")

    def toggle_camera(self) -> None:
        if self.camera_event.is_set():
            self.camera_event.clear()
            self.capture_event.clear()
            self.camera_button.configure(text="打开摄像头")
            self.capture_button.configure(text="开始连续拍摄（空格）", state=tk.DISABLED)
            self.status.set("正在关闭摄像头…")
        else:
            self.camera_event.set()
            self.camera_button.configure(text="关闭摄像头")
            self.status.set("正在连接 RealSense…")

    def set_pose_output(self, summary: str, matrices: str) -> None:
        self.pose_output.configure(state=tk.NORMAL)
        self.pose_output.delete("1.0", tk.END)
        self.pose_output.insert("1.0", f"{summary}\n{matrices}")
        self.pose_output.configure(state=tk.DISABLED)

    def toggle_capture(self, _event=None):
        if self.capture_button.instate(["disabled"]):
            return "break"
        if self.capture_event.is_set():
            self.capture_event.clear()
            self.capture_button.configure(text="开始连续拍摄（空格）")
            self.status.set(f"拍摄完成：{self.capture_dir}，共 {self.saved} 帧")
        else:
            stamp = datetime.now().strftime("%y%m%d_%H%M%S")
            capture_dir = SAVE_ROOT / stamp
            suffix = 1
            while capture_dir.exists():
                capture_dir = SAVE_ROOT / f"{stamp}_{suffix:02d}"
                suffix += 1
            (capture_dir / "orig").mkdir(parents=True)
            (capture_dir / "mask").mkdir()
            (capture_dir / "instances").mkdir()
            (capture_dir / "depth").mkdir()
            (capture_dir / "pose").mkdir()
            self.capture_dir = capture_dir
            self.saved = 0
            self.capture_event.set()
            self.capture_button.configure(text="停止连续拍摄（空格）")
            self.status.set(f"正在拍摄：{capture_dir}")
        return "break"

    def save_pair(
        self,
        original: np.ndarray,
        mask: np.ndarray,
        result,
        depth: np.ndarray,
        pose_records: list[dict],
        cad_name: str,
        intrinsics,
        depth_scale: float,
    ) -> None:
        if not self.capture_event.is_set() or self.capture_dir is None:
            return
        name = f"{self.saved:06d}.jpg"
        cv2.imwrite(
            str(self.capture_dir / "orig" / name),
            original,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        cv2.imwrite(
            str(self.capture_dir / "mask" / name),
            mask,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        )
        cv2.imwrite(str(self.capture_dir / "depth" / name.replace(".jpg", ".png")), depth)
        if result.masks is not None:
            masks = result.masks.data.detach().cpu().numpy()
            height, width = original.shape[:2]
            for index, instance_mask in enumerate(masks):
                binary = (instance_mask > 0.5).astype(np.uint8) * 255
                if binary.shape != (height, width):
                    binary = cv2.resize(binary, (width, height), interpolation=cv2.INTER_NEAREST)
                cv2.imwrite(
                    str(self.capture_dir / "instances" / f"{self.saved:06d}_{index:02d}.png"),
                    binary,
                )
        instance_data = []
        for record in pose_records:
            pose = record["pose"]
            item = {
                "track_id": record["track_id"],
                "detection_index": record["detection_index"],
                "bbox_xyxy": record["bbox_xyxy"],
                "confidence": record["confidence"],
                "valid": pose is not None,
            }
            if pose is not None:
                item.update(
                    {
                        "T_camera_object": pose.transform.tolist(),
                        "translation_m": pose.transform[:3, 3].tolist(),
                        "translation_mm": (pose.transform[:3, 3] * 1000.0).tolist(),
                        "rpy_deg": list(euler_xyz_degrees(pose.transform[:3, :3])),
                        "fitness": pose.fitness,
                        "rmse_m": pose.rmse,
                    }
                )
            instance_data.append(item)

        valid_instances = [item for item in instance_data if item["valid"]]
        pose_data = {
            "cad": cad_name,
            "backend": "open3d",
            "camera_frame": "color_optical",
            "camera_intrinsics": {
                "fx": intrinsics.fx,
                "fy": intrinsics.fy,
                "cx": intrinsics.ppx,
                "cy": intrinsics.ppy,
            },
            "depth_scale_m_per_unit": depth_scale,
            "instance_count": len(instance_data),
            "valid_count": len(valid_instances),
            "valid": bool(valid_instances),
            "instances": instance_data,
        }
        if valid_instances:
            first = valid_instances[0]
            pose_data.update(
                {
                    "primary_track_id": first["track_id"],
                    "T_camera_object": first["T_camera_object"],
                    "translation_m": first["translation_m"],
                    "translation_mm": first["translation_mm"],
                    "rpy_deg": first["rpy_deg"],
                    "fitness": first["fitness"],
                    "rmse_m": first["rmse_m"],
                }
            )
        (self.capture_dir / "pose" / name.replace(".jpg", ".json")).write_text(
            json.dumps(pose_data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.saved += 1

    def run(self) -> None:
        pipeline = None
        try:
            with self.model_lock:
                active_name = self.requested_model
            model = YOLO(str(MODELS[active_name]))
            device = 0 if torch.cuda.is_available() else "cpu"
            context = rs.context()
            with self.cad_lock:
                active_cad = self.requested_cad
            estimator = Open3DPoseEstimator(CADS[active_cad])
            tracks: dict[int, dict] = {}
            next_track_id = 1
            while not self.stop_event.is_set():
                if not self.camera_event.wait(0.1):
                    continue
                try:
                    devices = context.query_devices()
                    if len(devices) == 0:
                        raise RuntimeError("未检测到 RealSense")
                    camera = devices[0]
                    usb = camera.get_info(rs.camera_info.usb_type_descriptor)
                    if not usb.startswith("3"):
                        raise RuntimeError(f"当前是 USB {usb}，最高分辨率需要 USB 3.x")

                    config = rs.config()
                    config.enable_device(camera.get_info(rs.camera_info.serial_number))
                    config.enable_stream(rs.stream.color, *COLOR[:2], rs.format.bgr8, COLOR[2])
                    config.enable_stream(rs.stream.depth, *DEPTH[:2], rs.format.z16, DEPTH[2])
                    pipeline = rs.pipeline(context)
                    pipeline.start(config)
                    self.robot_writer.reset_tracking()
                    camera_serial = camera.get_info(rs.camera_info.serial_number)
                    align = rs.align(rs.stream.color)
                    profile = pipeline.get_active_profile()
                    color_intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
                    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
                    self.put(("ready", f"USB {usb} | RGB 1280×720@30 | 深度 1280×720@30 | Open3D | {device}"))

                    while not self.stop_event.is_set() and self.camera_event.is_set():
                        with self.model_lock:
                            requested_model = self.requested_model
                        if requested_model != active_name:
                            self.put(("status", f"正在切换模型：{requested_model}"))
                            try:
                                next_model = YOLO(str(MODELS[requested_model]))
                            except Exception as exc:
                                with self.model_lock:
                                    if self.requested_model == requested_model:
                                        self.requested_model = active_name
                                self.put(("model_error", requested_model, active_name, str(exc)))
                            else:
                                model = next_model
                                active_name = requested_model
                                tracks.clear()
                                next_track_id = 1
                        with self.cad_lock:
                            requested_cad = self.requested_cad
                        if requested_cad != active_cad:
                            self.put(("status", f"正在切换 CAD：{requested_cad}"))
                            estimator = Open3DPoseEstimator(CADS[requested_cad])
                            active_cad = requested_cad
                            tracks.clear()
                            next_track_id = 1
                        observation_started = time.monotonic()
                        frames = align.process(pipeline.wait_for_frames(3000))
                        color_frame = frames.get_color_frame()
                        depth_frame = frames.get_depth_frame()
                        if not color_frame or not depth_frame:
                            raise RuntimeError("RGB/深度帧不完整")
                        original = np.asanyarray(color_frame.get_data())
                        depth = np.asanyarray(depth_frame.get_data())
                        started = time.perf_counter()
                        with self.conf_lock:
                            conf = self.conf
                        result = model.predict(
                            original,
                            imgsz=960,
                            conf=conf,
                            iou=0.70,
                            retina_masks=True,
                            verbose=False,
                            device=device,
                        )[0]
                        mask = result.plot(line_width=2)
                        pose_records: list[dict] = []
                        unmatched_tracks = set(tracks)
                        if result.masks is not None:
                            instance_masks = result.masks.data.detach().cpu().numpy()
                            boxes = (
                                result.boxes.xyxy.detach().cpu().numpy()
                                if result.boxes is not None
                                else np.empty((0, 4), dtype=np.float32)
                            )
                            confidences = (
                                result.boxes.conf.detach().cpu().numpy()
                                if result.boxes is not None
                                else np.empty((0,), dtype=np.float32)
                            )
                            for index, instance_mask in enumerate(instance_masks):
                                binary = cv2.resize(
                                    (instance_mask > 0.5).astype(np.uint8),
                                    (original.shape[1], original.shape[0]),
                                    interpolation=cv2.INTER_NEAREST,
                                )
                                v, u = np.nonzero(binary)
                                if u.size == 0:
                                    continue
                                centroid = (float(u.mean()), float(v.mean()))
                                track_id = match_track_id(centroid, tracks, unmatched_tracks)
                                if track_id is None:
                                    track_id = next_track_id
                                    next_track_id += 1
                                    tracks[track_id] = {
                                        "centroid": centroid,
                                        "pose": None,
                                        "missed": 0,
                                    }
                                else:
                                    unmatched_tracks.remove(track_id)

                                target = estimator.point_cloud(
                                    depth,
                                    binary * 255,
                                    color_intrinsics,
                                    depth_scale,
                                )
                                previous = tracks[track_id]["pose"]
                                pose = estimator.estimate(target, previous)
                                tracks[track_id]["centroid"] = centroid
                                tracks[track_id]["missed"] = 0
                                if pose is not None:
                                    tracks[track_id]["pose"] = pose.transform

                                bbox = (
                                    boxes[index].astype(float).tolist()
                                    if index < len(boxes)
                                    else [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
                                )
                                confidence = float(confidences[index]) if index < len(confidences) else None
                                pose_records.append(
                                    {
                                        "track_id": track_id,
                                        "detection_index": index,
                                        "bbox_xyxy": bbox,
                                        "confidence": confidence,
                                        "pose": pose,
                                    }
                                )
                                cv2.putText(
                                    mask,
                                    f"ID {track_id}",
                                    (int(bbox[0]), max(18, int(bbox[1]) - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65,
                                    (0, 255, 255),
                                    2,
                                    cv2.LINE_AA,
                                )

                        for track_id in unmatched_tracks:
                            tracks[track_id]["missed"] += 1
                            if tracks[track_id]["missed"] > 15:
                                del tracks[track_id]

                        valid_records = [record for record in pose_records if record["pose"] is not None]
                        self.robot_writer.publish('ready', pose_records, started=observation_started,
                                                  camera_serial=camera_serial)
                        pose_lines = [
                            f"{active_cad} | {len(valid_records)}/{len(pose_records)} 个有效位姿"
                        ]
                        matrix_sections = []
                        for record in pose_records:
                            pose = record["pose"]
                            track_id = record["track_id"]
                            if pose is None:
                                pose_lines.append(
                                    f"ID {track_id} | 无有效配准 "
                                    f"(要求 fit≥{estimator.min_fitness:.2f}, "
                                    f"RMSE≤{estimator.max_rmse * 1000.0:.1f} mm)"
                                )
                                continue
                            translation_mm = pose.transform[:3, 3] * 1000.0
                            rpy = euler_xyz_degrees(pose.transform[:3, :3])
                            pose_lines.append(
                                f"ID {track_id} | X {translation_mm[0]:.1f} "
                                f"Y {translation_mm[1]:.1f} Z {translation_mm[2]:.1f} mm | "
                                f"R {rpy[0]:.1f} P {rpy[1]:.1f} Y {rpy[2]:.1f}° | "
                                f"fit {pose.fitness:.2f} | RMSE {pose.rmse * 1000.0:.1f} mm"
                            )
                            matrix_sections.append(
                                f"ID {track_id} T_camera_object：\n"
                                + "\n".join(
                                    "  " + " ".join(f"{value: .5f}" for value in row)
                                    for row in pose.transform
                                )
                            )
                        pose_text = "\n".join(pose_lines)
                        matrix_text = "\n\n".join(matrix_sections) or "T_camera_object：--"
                        self.save_pair(
                            original,
                            mask,
                            result,
                            depth,
                            pose_records,
                            active_cad,
                            color_intrinsics,
                            depth_scale,
                        )
                        count = len(result.boxes) if result.boxes is not None else 0
                        fps = 1.0 / max(time.perf_counter() - started, 1e-6)
                        rec = f" | REC {self.saved}" if self.capture_event.is_set() else ""
                        self.put(
                            (
                                "frame",
                                mask,
                                f"{active_name} | 目标 {count} | conf {conf:.2f} | "
                                f"{fps:.1f} FPS{rec}",
                                pose_text,
                                matrix_text,
                            )
                        )
                except RuntimeError as exc:
                    self.robot_writer.publish('error', error=str(exc))
                    if self.camera_event.is_set():
                        self.put(("status", f"{exc}；2 秒后重连"))
                        self.stop_event.wait(2)
                finally:
                    if pipeline is not None:
                        try:
                            pipeline.stop()
                        except RuntimeError:
                            pass
                        pipeline = None
                        self.robot_writer.publish('stopped')
                        tracks.clear()
                        next_track_id = 1
                    if not self.camera_event.is_set():
                        self.put(("camera_stopped", "摄像头已关闭"))
        except Exception as exc:
            self.robot_writer.publish('error', error=str(exc))
            self.put(("status", f"启动失败：{exc}"))

    def put(self, event: tuple) -> None:
        try:
            self.events.put_nowait(event)
        except queue.Full:
            try:
                self.events.get_nowait()
            except queue.Empty:
                pass
            self.events.put_nowait(event)

    def poll(self) -> None:
        try:
            event = self.events.get_nowait()
            if event[0] == "frame":
                self.capture_button.configure(state=tk.NORMAL)
                image = Image.fromarray(cv2.cvtColor(event[1], cv2.COLOR_BGR2RGB))
                image.thumbnail(
                    (max(1, self.view.winfo_width()), max(1, self.view.winfo_height())),
                    Image.Resampling.LANCZOS,
                )
                self.preview = ImageTk.PhotoImage(image)
                self.view.configure(image=self.preview, text="")
                self.status.set(event[2])
                self.set_pose_output(event[3], event[4])
            elif event[0] == "ready":
                self.capture_button.configure(state=tk.NORMAL)
                self.status.set(event[1])
            elif event[0] == "camera_stopped":
                self.capture_button.configure(state=tk.DISABLED)
                self.view.configure(image="", text="点击“打开摄像头”开始实时识别")
                self.preview = None
                self.status.set(event[1])
                self.set_pose_output("等待检测目标", "T_camera_object：--")
            elif event[0] == "model_error":
                _, failed, active, error = event
                if self.model_var.get() == failed:
                    self.model_var.set(active)
                self.status.set(f"模型切换失败：{failed}；继续使用 {active}：{error}")
            else:
                self.status.set(event[1])
        except queue.Empty:
            pass
        self.after(25, self.poll)

    def close(self) -> None:
        self.camera_event.clear()
        self.capture_event.clear()
        self.stop_event.set()
        self.withdraw()
        self.finish_close()

    def finish_close(self) -> None:
        # Let native PyTorch/Open3D calls return before Python destroys their
        # objects; terminating a daemon worker during startup can abort Python.
        if self.worker.is_alive():
            self.after(100, self.finish_close)
            return
        self.worker.join()
        self.robot_writer.publish('stopped')
        self.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--robot-output', type=Path, default=ROOT / 'runtime' / 'visual_latest.json')
    TestApp(parser.parse_args().robot_output).mainloop()
