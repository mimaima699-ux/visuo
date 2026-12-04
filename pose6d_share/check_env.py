from __future__ import annotations

import importlib
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIRED = ["cv2", "numpy", "open3d", "PIL", "pyrealsense2", "torch", "ultralytics"]


def main() -> int:
    errors: list[str] = []
    print(f"Python: {sys.version.split()[0]}")
    for name in REQUIRED:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "已导入")
            print(f"{name}: {version}")
        except Exception as exc:
            errors.append(f"{name}: {exc}")

    model = ROOT.parent / "ft32_l.pt"
    cad = ROOT / "models" / "cad" / "zhu_pian.obj"
    for label, path in (("模型", model), ("CAD", cad)):
        if path.is_file():
            print(f"{label}: {path.name} ({path.stat().st_size / 1024 / 1024:.1f} MB)")
        else:
            errors.append(f"缺少{label}: {path}")

    try:
        import torch

        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            try:
                test = torch.ones((16, 16), device="cuda")
                result = (test @ test).sum().item()
                print(f"CUDA 实际运算通过: {result}")
            except Exception as exc:
                errors.append(f"CUDA 实际运算失败: {exc}")
        else:
            print("警告: 未检测到 CUDA，将使用 CPU，速度会明显下降。")
    except Exception:
        pass

    try:
        import pyrealsense2 as rs

        devices = rs.context().query_devices()
        print(f"RealSense devices: {len(devices)}")
        for index, device in enumerate(devices):
            name = device.get_info(rs.camera_info.name)
            serial = device.get_info(rs.camera_info.serial_number)
            print(f"  [{index}] {name}, serial={serial}")
        if not devices:
            print("警告: 当前未连接 RealSense，相机连接后仍可启动程序。")
    except Exception as exc:
        errors.append(f"RealSense 检查失败: {exc}")

    if errors:
        print("\n环境检查失败:")
        for error in errors:
            print(f"- {error}")
        return 1
    print("\n环境检查通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
