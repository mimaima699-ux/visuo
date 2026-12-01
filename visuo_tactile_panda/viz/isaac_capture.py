"""
Isaac 视口取帧：全景（机械臂轨迹）+ 跟随手腕的近景（指垫–物体接触）。

用 viewport 渲染器回读（capture_viewport_to_buffer），不走 replicator/OmniGraph，
因此与 numpy 2.x 共存。帧异步到达：request() 后若干步内 grab() 拿到最新帧。
"""

from __future__ import annotations

import ctypes
from typing import Optional, Sequence, Tuple

import numpy as np


def _ensure_lights(stage) -> None:
    """主光从 +x 上方（相机侧）照向机械臂，另加环境光，避免物体背光发黑。"""
    from pxr import Gf, UsdLux

    if stage.GetPrimAtPath("/World/VideoKeyLight").IsValid():
        return
    dome = UsdLux.DomeLight.Define(stage, "/World/VideoDomeLight")
    dome.CreateIntensityAttr(700.0)
    key = UsdLux.DistantLight.Define(stage, "/World/VideoKeyLight")
    key.CreateIntensityAttr(3000.0)
    key.CreateAngleAttr(2.0)
    # DistantLight 沿局部 -Z 照射：先绕 Y 转使其朝 -x，再绕 X 下压
    key.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 55.0, 35.0))
    fill = UsdLux.DistantLight.Define(stage, "/World/VideoFillLight")
    fill.CreateIntensityAttr(1200.0)
    fill.AddRotateXYZOp().Set(Gf.Vec3f(-40.0, -30.0, 0.0))


def tint_subtrees(paths: Sequence[str], rgb: Sequence[float], name: str = "Tint") -> None:
    """给若干 prim 子树绑定纯色 PreviewSurface（覆盖导入材质）。"""
    import omni.usd
    from pxr import Gf, Sdf, UsdShade

    stage = omni.usd.get_context().get_stage()
    mat_path = f"/World/Looks/{name}"
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(c) for c in rgb]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.45)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for p in paths:
        prim = stage.GetPrimAtPath(p)
        if not prim.IsValid():
            continue
        api = UsdShade.MaterialBindingAPI.Apply(prim)
        api.Bind(mat, UsdShade.Tokens.strongerThanDescendants)


class _ViewportGrabber:
    def __init__(self, viewport_api) -> None:
        self.api = viewport_api
        self.latest: Optional[np.ndarray] = None
        self._pending = False

    def _on_capture(self, buffer, buffer_size, width, height, fmt) -> None:
        try:
            ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.POINTER(
                ctypes.c_byte * buffer_size
            )
            ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
            ptr = ctypes.pythonapi.PyCapsule_GetPointer(buffer, None)
            img = np.frombuffer(ptr.contents, dtype=np.uint8).reshape(height, width, 4)
            self.latest = img[..., :3].copy()
        except Exception:
            pass
        finally:
            self._pending = False

    def request(self) -> None:
        if self._pending:
            return
        from omni.kit.viewport.utility import capture_viewport_to_buffer

        self._pending = True
        capture_viewport_to_buffer(self.api, self._on_capture)


class IsaacCameraRig:
    MAIN_PATH = "/World/VideoCamMain"
    CLOSE_PATH = "/World/VideoCamClose"

    def __init__(
        self,
        main_eye: Sequence[float],
        main_target: Sequence[float],
        main_res: Tuple[int, int] = (960, 720),
        close_res: Tuple[int, int] = (480, 360),
        close_distance: float = 0.20,
    ) -> None:
        import omni.usd
        from omni.kit.viewport.utility import create_viewport_window, get_active_viewport
        from pxr import Gf, UsdGeom

        stage = omni.usd.get_context().get_stage()
        _ensure_lights(stage)
        tint_subtrees(["/fer/paxini_left_pad", "/fer/paxini_right_pad"], (0.15, 0.45, 0.95), "PaxiniBlue")
        for path, focal in ((self.MAIN_PATH, 18.0), (self.CLOSE_PATH, 30.0)):
            cam = UsdGeom.Camera.Define(stage, path)
            cam.CreateFocalLengthAttr(focal)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        self.close_distance = float(close_distance)
        self._look(self.MAIN_PATH, main_eye, main_target)

        main_vp = get_active_viewport()
        main_vp.camera_path = self.MAIN_PATH
        main_vp.set_texture_resolution(tuple(main_res))
        self._main = _ViewportGrabber(main_vp)

        self._close: Optional[_ViewportGrabber] = None
        self._close_window = None
        try:
            self._close_window = create_viewport_window(
                "Contact Close-up",
                width=close_res[0],
                height=close_res[1] + 40,
                position_x=40,
                position_y=60,
                camera_path=self.CLOSE_PATH,
            )
            close_vp = self._close_window.viewport_api
            close_vp.set_texture_resolution(tuple(close_res))
            self._close = _ViewportGrabber(close_vp)
        except Exception as e:
            print(f"[视频][警告] 近景视口创建失败，仅录全景: {e}")

    @staticmethod
    def _look(path: str, eye: Sequence[float], target: Sequence[float]) -> None:
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(
            eye=np.asarray(eye, dtype=np.float64),
            target=np.asarray(target, dtype=np.float64),
            camera_prim_path=path,
        )

    def follow_pads(self, p_left: np.ndarray, p_right: np.ndarray) -> None:
        """近景相机沿垂直于双垫连线的水平方向看过去，接触点位于画面左右两侧。"""
        mid = 0.5 * (p_left + p_right)
        u = np.asarray(p_right - p_left, dtype=np.float64).copy()
        u[2] = 0.0
        u /= np.linalg.norm(u) + 1e-12
        v = np.cross(np.array([0.0, 0.0, 1.0]), u)
        # 取基座外侧（+x 半空间）一面，避免相机钻进机械臂
        if v[0] < 0:
            v = -v
        eye = mid + self.close_distance * v + np.array([0.0, 0.0, 0.035])
        self._look(self.CLOSE_PATH, eye, mid)

    def request(self) -> None:
        self._main.request()
        if self._close is not None:
            self._close.request()

    def grab(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        return self._main.latest, (self._close.latest if self._close else None)

    def close(self) -> None:
        if self._close_window is not None:
            try:
                self._close_window.destroy()
            except Exception:
                pass
