"""左右并排视频：左 = 仿真全景（含近景画中画），右 = 局部几何生成面板。

默认用 ffmpeg/libx264 写出 Cursor / Chromium 可播的 H.264（yuv420p）。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
)


def _load_font(size: int):
    from PIL import ImageFont

    for p in _FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _fit(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """等比缩放后居中裁剪到 size=(w,h)。"""
    import cv2

    w, h = size
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih)
    r = cv2.resize(img, (max(int(round(iw * s)), w), max(int(round(ih * s)), h)), interpolation=cv2.INTER_AREA)
    y0 = (r.shape[0] - h) // 2
    x0 = (r.shape[1] - w) // 2
    return r[y0 : y0 + h, x0 : x0 + w]


def _find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _even_size(size: Tuple[int, int]) -> Tuple[int, int]:
    """H.264 yuv420p 要求宽高为偶数。"""
    w, h = size
    return w - (w % 2), h - (h % 2)


class SideBySideRecorder:
    def __init__(
        self,
        path: Path,
        fps: int = 30,
        left_size: Tuple[int, int] = (960, 720),
        right_size: Tuple[int, int] = (720, 720),
        pip_size: Tuple[int, int] = (400, 225),
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self.left_size = left_size
        self.right_size = right_size
        self.pip_size = pip_size
        self.size = _even_size((left_size[0] + right_size[0], max(left_size[1], right_size[1])))
        self._proc: Optional[subprocess.Popen] = None
        self._writer = None
        self.frames = 0
        self.codec = "pending"
        self.status = ""
        self._font = _load_font(22)
        self._font_small = _load_font(17)
        self._last_left: Optional[np.ndarray] = None

    def _open_ffmpeg(self, ffmpeg: str) -> None:
        w, h = self.size
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self.codec = "libx264"

    def _open_opencv_fallback(self) -> None:
        """无 ffmpeg 时退回 OpenCV；Windows 上常变成 mp4v，Cursor 可能无法播放。"""
        import cv2
        import warnings

        for code in ("avc1", "H264", "mp4v"):
            w = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*code), self.fps, self.size)
            if w.isOpened():
                self._writer = w
                self.codec = code
                if code == "mp4v":
                    warnings.warn(
                        "未找到 ffmpeg，已用 OpenCV mp4v 导出；Cursor 内置播放器通常无法播放。"
                        "请 pip install imageio-ffmpeg 或把 ffmpeg 加入 PATH 后重跑。",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                return
        raise RuntimeError(f"无法创建视频: {self.path}")

    def _open(self) -> None:
        ffmpeg = _find_ffmpeg()
        if ffmpeg:
            try:
                self._open_ffmpeg(ffmpeg)
                return
            except Exception:
                self._proc = None
        self._open_opencv_fallback()

    def compose(
        self,
        main: Optional[np.ndarray],
        close: Optional[np.ndarray],
        panel: np.ndarray,
    ) -> np.ndarray:
        from PIL import Image, ImageDraw

        lw, lh = self.left_size
        if main is None:
            left = self._last_left if self._last_left is not None else np.zeros((lh, lw, 3), np.uint8)
        else:
            left = _fit(main, (lw, lh)).copy()
            if close is not None:
                pw, ph = self.pip_size
                pip = _fit(close, (pw, ph))
                x0, y0 = lw - pw - 14, 14
                left[y0 - 3 : y0 + ph + 3, x0 - 3 : x0 + pw + 3] = (240, 240, 240)
                left[y0 : y0 + ph, x0 : x0 + pw] = pip
            self._last_left = left
        right = _fit(panel, self.right_size)

        canvas = np.full((self.size[1], self.size[0], 3), 255, np.uint8)
        canvas[:lh, :lw] = left
        canvas[: self.right_size[1], lw : lw + self.right_size[0]] = right
        canvas[:, lw - 1 : lw + 1] = (200, 200, 200)

        im = Image.fromarray(canvas)
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, 470, 40], fill=(20, 20, 20))
        dr.text((12, 7), "机械臂多方位抓取仿真 (Isaac Sim)", font=self._font, fill=(255, 255, 255))
        if close is not None:
            pw, ph = self.pip_size
            x0, y0 = lw - pw - 14, 14
            dr.rectangle([x0, y0 + ph - 28, x0 + pw, y0 + ph], fill=(20, 20, 20))
            dr.text((x0 + 8, y0 + ph - 25), "近景：指垫–圆柱接触（青点 = 激活触元）", font=self._font_small, fill=(255, 255, 255))
        if self.status:
            dr.rectangle([0, lh - 40, lw - 2, lh], fill=(20, 20, 20))
            dr.text((12, lh - 33), self.status, font=self._font_small, fill=(255, 230, 120))
        return np.asarray(im)

    def write(self, frame_rgb: np.ndarray) -> None:
        if self._proc is None and self._writer is None:
            self._open()

        frame = np.asarray(frame_rgb, dtype=np.uint8)
        if frame.shape[0] != self.size[1] or frame.shape[1] != self.size[0]:
            import cv2

            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)

        if self._proc is not None:
            assert self._proc.stdin is not None
            try:
                self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            except BrokenPipeError as e:
                err = ""
                if self._proc.stderr is not None:
                    err = self._proc.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"ffmpeg 写入失败: {err or e}") from e
        else:
            import cv2

            self._writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        self.frames += 1

    def close(self) -> None:
        if self._proc is not None:
            assert self._proc.stdin is not None
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            err = ""
            if self._proc.stderr is not None:
                err = self._proc.stderr.read().decode("utf-8", errors="replace")
            rc = self._proc.wait(timeout=120)
            self._proc = None
            if rc != 0:
                raise RuntimeError(f"ffmpeg 退出码 {rc}: {err.strip() or 'unknown error'}")
        if self._writer is not None:
            self._writer.release()
            self._writer = None
