"""
局部几何建图面板：点云生长 + 当前帧双垫 20×20 二值触觉图 + 几何中心 / 相对位姿矩阵。

interactive=True 时同时弹出实时窗口（TkAgg）；render_array() 供视频合成。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np


class LocalGeometryPanel:
    def __init__(
        self,
        title: str = "Local Geometry Map",
        size_px: Tuple[int, int] = (720, 720),
        interactive: bool = False,
        x_offset: int = 1320,
        y_offset: int = 60,
        dpi: int = 100,
    ) -> None:
        import matplotlib

        self.interactive = False
        if interactive:
            try:
                matplotlib.use("TkAgg", force=True)
                self.interactive = True
            except Exception:
                matplotlib.use("Agg", force=True)
        else:
            matplotlib.use("Agg", force=True)

        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        self._plt = plt
        if self.interactive:
            plt.ion()
        w, h = size_px
        self.size_px = (int(w), int(h))
        self.fig = plt.figure(title, figsize=(w / dpi, h / dpi), dpi=dpi, facecolor="white")
        try:
            self.fig.canvas.manager.set_window_title(title)
        except Exception:
            pass

        gs = GridSpec(
            3, 2, height_ratios=[3.0, 1.15, 1.25], hspace=0.32, wspace=0.12,
            left=0.04, right=0.96, top=0.95, bottom=0.02, figure=self.fig,
        )
        self.ax3d = self.fig.add_subplot(gs[0, :], projection="3d")
        self.ax_tl = self.fig.add_subplot(gs[1, 0])
        self.ax_tr = self.fig.add_subplot(gs[1, 1])
        self.ax_text = self.fig.add_subplot(gs[2, :])
        self.ax_text.axis("off")
        self._label_txt = self.ax_text.text(
            0.0, 1.0, "", transform=self.ax_text.transAxes, va="top", ha="left", fontsize=10,
        )
        self._mat_txt = self.ax_text.text(
            0.0, 0.52, "", transform=self.ax_text.transAxes, va="top", ha="left",
            family="monospace", fontsize=10,
        )
        self._img_l = self._init_tactile(self.ax_tl, "左指垫 20×20 (当前帧)")
        self._img_r = self._init_tactile(self.ax_tr, "右指垫 20×20 (当前帧)")
        self._title = ""
        self._cached: Optional[np.ndarray] = None
        if self.interactive:
            self._place_window(x_offset, y_offset, w, h)
        self.update(None, label="等待接触")

    @staticmethod
    def _init_tactile(ax, title: str):
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        return ax.imshow(np.zeros((20, 20)), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")

    def _place_window(self, x: int, y: int, w: int, h: int) -> None:
        try:
            win = self.fig.canvas.manager.window
            if hasattr(win, "wm_geometry"):
                win.wm_geometry(f"{w}x{h}+{x}+{y}")
        except Exception:
            pass

    @staticmethod
    def _frame_colors(frame_ids: np.ndarray) -> np.ndarray:
        n = max(int(frame_ids.max()) + 1, 1) if frame_ids.size else 1
        t = frame_ids.astype(np.float64) / max(n - 1, 1)
        return np.column_stack([0.12 + 0.78 * t, 0.85 - 0.45 * t, 0.95 - 0.6 * t])

    def update(
        self,
        mapper,
        label: str = "",
        tactile: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """刷新面板。tactile: {'left': (20,20) bool, 'right': ...}"""
        ax = self.ax3d
        ax.cla()
        pts = np.zeros((0, 3)) if mapper is None else np.asarray(mapper.points).reshape(-1, 3)
        fids = np.zeros(0, int) if mapper is None else np.asarray(mapper.frame_ids).reshape(-1)
        ax.set_title(f"局部几何生成（基座系） | {label} | 点数 {len(pts)}", fontsize=11)
        ax.set_xlabel("X [m]", fontsize=8)
        ax.set_ylabel("Y [m]", fontsize=8)
        ax.set_zlabel("Z [m]", fontsize=8)
        ax.tick_params(labelsize=7)

        if tactile is not None:
            for img, side in ((self._img_l, "left"), (self._img_r, "right")):
                m = tactile.get(side)
                if m is not None:
                    img.set_data(np.asarray(m, dtype=np.float64))
            nl = int(np.asarray(tactile.get("left", 0)).sum())
            nr = int(np.asarray(tactile.get("right", 0)).sum())
            self.ax_tl.set_title(f"左指垫 20×20  激活 {nl}/400", fontsize=9)
            self.ax_tr.set_title(f"右指垫 20×20  激活 {nr}/400", fontsize=9)

        if len(pts) == 0:
            ax.text2D(0.35, 0.5, "尚无接触点", transform=ax.transAxes, fontsize=12)
            self._label_txt.set_text("几何中心: —\n相对位姿 T(base←local): 尚未估计")
            self._mat_txt.set_text("")
        else:
            c = self._frame_colors(fids)
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=c, s=6, depthshade=False, linewidths=0)
            T = np.asarray(mapper.pose, dtype=np.float64)
            o = T[:3, 3]
            lo, hi = pts.min(0), pts.max(0)
            span = float(np.max(hi - lo) * 0.5 + 0.008)
            L = 0.8 * span
            for i, col in enumerate(("#d62728", "#2ca02c", "#1f5fd6")):
                a = T[:3, i]
                ax.plot([o[0], o[0] + L * a[0]], [o[1], o[1] + L * a[1]], [o[2], o[2] + L * a[2]],
                        color=col, linewidth=2.6)
            ax.scatter([o[0]], [o[1]], [o[2]], c="k", s=50, marker="x")
            mid = 0.5 * (lo + hi)
            ax.set_xlim(mid[0] - span, mid[0] + span)
            ax.set_ylim(mid[1] - span, mid[1] + span)
            ax.set_zlim(mid[2] - span, mid[2] + span)
            try:
                ax.set_box_aspect((1, 1, 1))
            except Exception:
                pass
            ax.view_init(elev=28, azim=-60)
            n_frames = int(np.unique(fids).size)
            self._label_txt.set_text(
                f"几何中心 (基座系): [{o[0]:+.4f}, {o[1]:+.4f}, {o[2]:+.4f}] m"
                f"    帧数 {n_frames}\n"
                "局部几何相对基座位姿 T(base←local):"
            )
            rows = [
                "  [" + "  ".join(f"{v:+.4f}" for v in T[r]) + "]" for r in range(4)
            ]
            self._mat_txt.set_text("\n".join(rows))

        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())
        self._cached = buf[..., :3].copy()
        if self.interactive:
            try:
                self.fig.canvas.flush_events()
                self._plt.pause(0.001)
            except Exception:
                self.interactive = False

    def render_array(self) -> np.ndarray:
        if self._cached is None:
            self.fig.canvas.draw()
            self._cached = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        return self._cached

    def close(self) -> None:
        try:
            self._plt.close(self.fig)
        except Exception:
            pass
