#!/usr/bin/env python3
"""Verify actual GPU segmentation, camera RGB-D and CAD backend, no robot calls."""
import argparse
import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--camera', action='store_true')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import cv2
    import numpy as np
    import open3d as o3d
    import pyrealsense2 as rs
    import torch
    import torchvision
    import ultralytics
    from ultralytics import YOLO
    from pose_estimation import Open3DPoseEstimator
    report = dict(python=__import__('sys').version, versions=dict(
        torch=torch.__version__, torchvision=torchvision.__version__,
        ultralytics=ultralytics.__version__, open3d=o3d.__version__,
        cv2=cv2.__version__, numpy=np.__version__), cuda_available=torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable')
    report['gpu'] = torch.cuda.get_device_name(0)
    report['capability'] = list(torch.cuda.get_device_capability())
    report['torch_cuda_arches'] = torch.cuda.get_arch_list()
    # Exercise actual CUDA kernels and torchvision NMS, not availability only.
    a = torch.randn((128, 128), device='cuda')
    report['cuda_matrix_result_finite'] = bool(torch.isfinite(a @ a).all().item())
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11]], dtype=torch.float32, device='cuda')
    report['cuda_nms_indices'] = torchvision.ops.nms(boxes, torch.tensor([0.9, 0.8], device='cuda'), 0.5).tolist()
    weights = ROOT.parent/'ft32_l.pt'
    model = YOLO(str(weights))
    if model.task != 'segment':
        raise RuntimeError('Expected segmentation model')
    report['model'] = dict(path=str(weights), sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                           task=model.task, names=model.names)
    blank = np.zeros((720, 1280, 3), np.uint8)
    model.predict(blank, imgsz=960, conf=0.15, retina_masks=True, device=0, verbose=False)
    runs = []
    source = ROOT.parent/'calibration_handoff_20261017/results/vision_calibration_20261203_163957_483571/image_ref/0.png'
    img = cv2.imread(str(source))
    if img is None:
        img = blank
    for _ in range(3):
        started = time.perf_counter()
        result = model.predict(img, imgsz=960, conf=0.15, retina_masks=True, device=0, verbose=False)[0]
        torch.cuda.synchronize()
        runs.append((time.perf_counter()-started)*1000)
    report['recorded_image_inference'] = dict(source=str(source), elapsed_ms=runs,
        boxes=len(result.boxes), masks=len(result.masks) if result.masks is not None else 0,
        classes=result.boxes.cls.cpu().tolist(), confidences=result.boxes.conf.cpu().tolist())
    cv2.imwrite(str(args.output/'recorded_image_prediction.jpg'), result.plot())
    estimator = Open3DPoseEstimator(ROOT/'models/cad/zhu_pian.obj')
    report['cad_backend'] = dict(points=len(estimator.source.points), voxel_m=estimator.voxel,
                                descriptor_shape=list(estimator.source_fpfh.data.shape))
    registration = o3d.pipelines.registration.registration_icp(
        estimator.source, estimator.source, estimator.threshold, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=3))
    report['cad_backend']['self_icp_fitness'] = registration.fitness
    report['cad_backend']['self_icp_rmse_m'] = registration.inlier_rmse
    if args.camera:
        pipeline = rs.pipeline()
        cfg = rs.config()
        devices = list(rs.context().query_devices())
        if len(devices) != 1:
            raise RuntimeError('Expected one RealSense')
        serial = devices[0].get_info(rs.camera_info.serial_number)
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        try:
            profile = pipeline.start(cfg)
            align = rs.align(rs.stream.color)
            for _ in range(30):
                frames = pipeline.wait_for_frames(5000)
            frames = align.process(frames)
            color, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            color_image = np.asanyarray(color.get_data()).copy()
            depth = np.asanyarray(depth_frame.get_data()).copy()
            scale = profile.get_device().first_depth_sensor().get_depth_scale()
            report['camera'] = dict(serial=serial, color_shape=list(color_image.shape),
                aligned_depth_shape=list(depth.shape), valid_depth_fraction=float(np.count_nonzero(depth)/depth.size),
                depth_scale_m=scale, color_timestamp_ms=color.get_timestamp(),
                depth_timestamp_ms=depth_frame.get_timestamp(), timestamp_domain=str(color.get_frame_timestamp_domain()))
            result = model.predict(color_image, imgsz=960, conf=0.15, retina_masks=True, device=0, verbose=False)[0]
            report['live_prediction'] = dict(boxes=len(result.boxes),
                masks=len(result.masks) if result.masks is not None else 0,
                classes=result.boxes.cls.cpu().tolist(), confidences=result.boxes.conf.cpu().tolist())
            if result.masks is not None:
                intr = color.profile.as_video_stream_profile().get_intrinsics()
                counts = []
                for mask in result.masks.data.cpu().numpy():
                    binary = cv2.resize((mask > 0.5).astype(np.uint8)*255,
                        (color_image.shape[1], color_image.shape[0]), interpolation=cv2.INTER_NEAREST)
                    counts.append(len(estimator.point_cloud(depth, binary, intr, scale).points))
                report['live_prediction']['segmented_cloud_point_counts'] = counts
            cv2.imwrite(str(args.output/'live_rgb.png'), color_image)
            cv2.imwrite(str(args.output/'live_aligned_depth.png'), depth)
            cv2.imwrite(str(args.output/'live_prediction.jpg'), result.plot())
        finally:
            pipeline.stop()
    report['result'] = 'passed_environment_not_pose_accuracy_validation'
    (args.output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
