"""
Paxini PX6AX GEN4 物理接口适配层（学生作业入口）。

仿真侧已经把触觉统一成 ``PaxiniReading``（见 ``env/tactile_sensor.py``）。
实机验证时，请在本文件实现厂商 SDK / 串口 / USB 读数，并转换成同一结构，
这样建图、可视化、位姿估计代码无需改动。

约定（与仿真 demo 一致）：
  - 双垫："left" / "right"
  - 默认触元网格 20×20，间距 1 mm，垫尺寸 20×20 mm（demo 覆盖了 URDF 的 22×36）
  - ``activations`` / ``contact_mask`` 长度 = 400，行优先：先沿垫宽 x，再沿垫长 z
  - 传感面法向朝向对侧手指（左垫 -y，右垫 +y）

最小接入流程::

    from sensors.paxini_hw import PaxiniHardwareDriver

    drv = PaxiniHardwareDriver(port="COM3")   # 按实际改
    drv.open()
    frame = drv.read()                      # Dict[str, PaxiniReading]
    drv.close()

联调脚本::

    python -m scripts.smoke_paxini_hw --port COM3
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np

from env.tactile_sensor import PaxiniReading, PaxiniPX6AXSensor, build_dual_paxini_sensors


@dataclass
class PaxiniHwConfig:
    """硬件侧网格与标定参数；可按厂商文档修改。"""

    port: str = "COM3"
    baudrate: int = 115200
    # demo 默认；若固件输出其他分辨率，改这里并同步 configs
    pad_size: Sequence[float] = (0.020, 0.020)
    taxel_spacing: float = 0.001
    thickness: float = 0.0
    force_threshold: float = 0.5
    binary: bool = True
    # 若 SDK 行/列顺序与仿真不一致，置 True 做转置或翻转
    transpose: bool = False
    flip_u: bool = False  # 沿垫宽翻转
    flip_v: bool = False  # 沿垫长翻转


class PaxiniHardwareDriver:
    """
    物理传感器驱动骨架。

    学生必须实现：
      - ``_open_device`` / ``_close_device``
      - ``_read_raw_frames`` → 左右两垫的原始阵列（推荐 float，形状 (H, W) 或 (K,)）

    可选实现：
      - ``_normalize``：把厂商量纲映射到 [0,1] 或牛顿
    """

    def __init__(self, config: Optional[PaxiniHwConfig] = None, **kwargs) -> None:
        self.cfg = config or PaxiniHwConfig(**kwargs)
        self.sensors: Dict[str, PaxiniPX6AXSensor] = build_dual_paxini_sensors(
            pad_size=self.cfg.pad_size,
            thickness=self.cfg.thickness,
            taxel_spacing=self.cfg.taxel_spacing,
            force_threshold=self.cfg.force_threshold,
            binary=self.cfg.binary,
        )
        self._opened = False
        self._handle = None

    @property
    def grid_shape(self):
        return self.sensors["left"].grid_shape  # (nz, nx)

    @property
    def num_taxels(self) -> int:
        return self.sensors["left"].num_taxels

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def open(self) -> None:
        if self._opened:
            return
        self._handle = self._open_device()
        self._opened = True

    def close(self) -> None:
        if not self._opened:
            return
        try:
            self._close_device(self._handle)
        finally:
            self._handle = None
            self._opened = False

    def __enter__(self) -> "PaxiniHardwareDriver":
        self.open()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 读数
    # ------------------------------------------------------------------
    def read(self, pad_poses: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, PaxiniReading]:
        """
        读一帧并转成仿真同构的 ``PaxiniReading``。

        Args:
            pad_poses: 可选，各垫在世界系的 4×4 位姿（实机用 FK 得到）。
                       若为 None，``contact_points_world`` 填垫局部触元坐标。
        """
        if not self._opened:
            raise RuntimeError("先调用 open()")
        raw = self._read_raw_frames()
        out: Dict[str, PaxiniReading] = {}
        for side in ("left", "right"):
            if side not in raw:
                raise KeyError(f"原始帧缺少 {side} 垫")
            act = self._to_activations(raw[side])
            sensor = self.sensors[side]
            if pad_poses is not None and side in pad_poses:
                pts = sensor.taxel_points_world(pad_poses[side])
            else:
                pts = sensor.taxel_points_local
            if self.cfg.binary:
                mask = act > 0.0
            else:
                mask = act >= self.cfg.force_threshold
            out[side] = PaxiniReading(
                activations=act.astype(np.float64),
                forces=act.astype(np.float64),  # 若有标定力，在 _normalize 里写入牛顿后改这里
                contact_points_world=pts,
                contact_mask=mask,
                pad_name=side,
            )
        return out

    def read_arrays(self) -> Dict[str, np.ndarray]:
        """便捷：返回左右 (H, W) 激活图，便于示波器式联调。"""
        frame = self.read()
        h, w = self.grid_shape
        return {k: v.activations.reshape(h, w) for k, v in frame.items()}

    # ------------------------------------------------------------------
    # 学生实现区
    # ------------------------------------------------------------------
    def _open_device(self):
        """打开串口 / USB / 厂商 SDK。返回句柄（可为 None）。"""
        raise NotImplementedError(
            "请在 sensors/paxini_hw.py 实现 _open_device()："
            f"连接 {self.cfg.port} @ {self.cfg.baudrate}"
        )

    def _close_device(self, handle) -> None:
        """关闭设备。"""
        raise NotImplementedError("请实现 _close_device()")

    def _read_raw_frames(self) -> Dict[str, np.ndarray]:
        """
        从硬件读一帧。

        Returns:
            {"left": array, "right": array}
            每个 array 可为 (H, W)、(W, H) 或长度 K=H*W 的向量。
            数值可为原始 ADC、压力、或已经归一化的 [0,1]。
        """
        raise NotImplementedError("请实现 _read_raw_frames()")

    def _normalize(self, raw: np.ndarray) -> np.ndarray:
        """
        厂商原始值 → [0, 1]（或保留牛顿，并改 read() 里 forces）。
        默认：按本帧最大值归一；全零则保持零。
        """
        x = np.asarray(raw, dtype=np.float64)
        m = float(np.max(x)) if x.size else 0.0
        if m <= 0:
            return np.zeros_like(x, dtype=np.float64)
        return np.clip(x / m, 0.0, 1.0)

    def _to_activations(self, raw: np.ndarray) -> np.ndarray:
        """原始阵列 → 长度 K 的一维激活，顺序与仿真触元一致。"""
        h, w = self.grid_shape
        x = np.asarray(raw, dtype=np.float64)
        if x.ndim == 1:
            if x.size != h * w:
                raise ValueError(f"期望 {h * w} 触元，收到 {x.size}")
            x = x.reshape(h, w)
        elif x.ndim == 2:
            if self.cfg.transpose:
                x = x.T
            if x.shape != (h, w):
                raise ValueError(f"阵列形状 {x.shape} 与网格 {(h, w)} 不符（可试 transpose=True）")
        else:
            raise ValueError(f"不支持的 raw 维数: {x.ndim}")
        if self.cfg.flip_u:
            x = np.flip(x, axis=1)
        if self.cfg.flip_v:
            x = np.flip(x, axis=0)
        act = self._normalize(x).reshape(-1)
        if self.cfg.binary:
            act = (act >= self.cfg.force_threshold).astype(np.float64)
        return act
