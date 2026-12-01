"""
物理 Paxini 接口冒烟：打开设备 → 连续读若干帧 → 打印激活统计 → 可选保存一帧。

用法::

    # 未实现驱动时会提示 NotImplementedError（正常）
    python -m scripts.smoke_paxini_hw --dry-run

    # 实现 sensors/paxini_hw.py 后：
    python -m scripts.smoke_paxini_hw --port COM3 --frames 30 --save outputs/hw_frame.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parents[1]
if str(_PKG) not in sys.path:
    sys.path.insert(0, str(_PKG))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Paxini 物理接口冒烟")
    ap.add_argument("--port", default="COM3")
    ap.add_argument("--baudrate", type=int, default=115200)
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--save", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="不连硬件，只检查接口形状")
    args = ap.parse_args(argv)

    from sensors.paxini_hw import PaxiniHardwareDriver, PaxiniHwConfig

    cfg = PaxiniHwConfig(port=args.port, baudrate=args.baudrate)
    drv = PaxiniHardwareDriver(cfg)
    print(f"[HW] 网格 {drv.grid_shape}  触元 {drv.num_taxels}  port={cfg.port}")

    if args.dry_run:
        # 用假数据走通 _to_activations 路径
        h, w = drv.grid_shape
        fake = {
            "left": np.random.rand(h, w) * 0.2,
            "right": np.zeros((h, w)),
        }
        fake["left"][h // 2, w // 2] = 1.0
        act_l = drv._to_activations(fake["left"])
        act_r = drv._to_activations(fake["right"])
        print(f"[dry-run] L sum={act_l.sum():.0f}  R sum={act_r.sum():.0f}  OK")
        print("下一步：在 sensors/paxini_hw.py 实现 _open_device / _read_raw_frames / _close_device")
        return 0

    try:
        drv.open()
    except NotImplementedError as e:
        print(f"[HW] 驱动未实现: {e}")
        print("请编辑 sensors/paxini_hw.py 后重试；可用 --dry-run 先检查数据排布。")
        return 2

    period = 1.0 / max(args.hz, 1e-3)
    last = None
    try:
        for i in range(args.frames):
            t0 = time.time()
            frame = drv.read()
            last = frame
            ml = int(frame["left"].contact_mask.sum())
            mr = int(frame["right"].contact_mask.sum())
            print(f"  frame {i + 1:03d}/{args.frames}  激活 L={ml:3d} R={mr:3d}")
            dt = time.time() - t0
            if dt < period:
                time.sleep(period - dt)
    finally:
        drv.close()

    if args.save and last is not None:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        h, w = drv.grid_shape
        np.savez(
            args.save,
            left=last["left"].activations.reshape(h, w),
            right=last["right"].activations.reshape(h, w),
            mask_left=last["left"].contact_mask.reshape(h, w),
            mask_right=last["right"].contact_mask.reshape(h, w),
        )
        print(f"[HW] 已保存 {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
