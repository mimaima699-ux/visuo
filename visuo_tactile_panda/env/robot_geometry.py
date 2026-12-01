"""
从 URDF 读取机器人碰撞几何（mesh / box），按关节角做正运动学，
输出各碰撞体表面采样点——与 PhysX 使用的碰撞形状一致，供抓取/避障规划。
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _rpy_xyz(elem) -> np.ndarray:
    T = np.eye(4)
    if elem is None:
        return T
    xyz = [float(v) for v in elem.get("xyz", "0 0 0").split()]
    r, p, y = [float(v) for v in elem.get("rpy", "0 0 0").split()]
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    T[:3, :3] = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array(
        [[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]
    ) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    T[:3, 3] = xyz
    return T


def _axis_motion(joint_type: str, axis: np.ndarray, value: float) -> np.ndarray:
    T = np.eye(4)
    if joint_type in ("revolute", "continuous"):
        a = axis / np.linalg.norm(axis)
        K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        T[:3, :3] = np.eye(3) + np.sin(value) * K + (1 - np.cos(value)) * K @ K
    elif joint_type == "prismatic":
        T[:3, 3] = axis * value
    return T


@dataclass
class _Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    mimic: Optional[str]


class RobotCollisionModel:
    def __init__(self, urdf: Path, spacing: float = 0.006) -> None:
        import trimesh

        root = ET.parse(str(urdf)).getroot()
        self.joints: Dict[str, _Joint] = {}
        children = set()
        for j in root.findall("joint"):
            mimic = j.find("mimic")
            jt = _Joint(
                name=j.get("name"),
                type=j.get("type"),
                parent=j.find("parent").get("link"),
                child=j.find("child").get("link"),
                origin=_rpy_xyz(j.find("origin")),
                axis=np.array([float(v) for v in (j.find("axis").get("xyz") if j.find("axis") is not None else "1 0 0").split()]),
                mimic=mimic.get("joint") if mimic is not None else None,
            )
            self.joints[jt.name] = jt
            children.add(jt.child)
        links = [l.get("name") for l in root.findall("link")]
        self.root_link = next(l for l in links if l not in children)
        self._child_joints: Dict[str, List[_Joint]] = {}
        for jt in self.joints.values():
            self._child_joints.setdefault(jt.parent, []).append(jt)

        rng = np.random.default_rng(0)
        self.link_points: Dict[str, np.ndarray] = {}
        for l in root.findall("link"):
            pts = []
            for col in l.findall("collision"):
                T = _rpy_xyz(col.find("origin"))
                g = col.find("geometry")
                mesh = None
                if g.find("mesh") is not None:
                    mesh = trimesh.load(g.find("mesh").get("filename"), force="mesh")
                    scale = g.find("mesh").get("scale")
                    if scale:
                        mesh.apply_scale([float(s) for s in scale.split()])
                elif g.find("box") is not None:
                    mesh = trimesh.creation.box(extents=[float(s) for s in g.find("box").get("size").split()])
                elif g.find("cylinder") is not None:
                    c = g.find("cylinder")
                    mesh = trimesh.creation.cylinder(radius=float(c.get("radius")), height=float(c.get("length")))
                elif g.find("sphere") is not None:
                    mesh = trimesh.creation.icosphere(radius=float(g.find("sphere").get("radius")))
                if mesh is None:
                    continue
                n = max(int(mesh.area / spacing**2), 8)
                p, _ = trimesh.sample.sample_surface(mesh, n, seed=rng)
                p = np.concatenate([p, mesh.vertices])
                pts.append(p @ T[:3, :3].T + T[:3, 3])
            if pts:
                self.link_points[l.get("name")] = np.concatenate(pts)

    def link_transforms(self, joint_values: Dict[str, float]) -> Dict[str, np.ndarray]:
        out = {self.root_link: np.eye(4)}
        stack = [self.root_link]
        while stack:
            parent = stack.pop()
            for jt in self._child_joints.get(parent, []):
                v = joint_values.get(jt.mimic if jt.mimic else jt.name, 0.0)
                out[jt.child] = out[parent] @ jt.origin @ _axis_motion(jt.type, jt.axis, float(v))
                stack.append(jt.child)
        return out

    def points(self, joint_values: Dict[str, float], links: Optional[Sequence[str]] = None) -> np.ndarray:
        T = self.link_transforms(joint_values)
        names = links if links is not None else list(self.link_points)
        return np.concatenate(
            [self.link_points[n] @ T[n][:3, :3].T + T[n][:3, 3] for n in names if n in self.link_points]
        )


class FrankaCollision:
    """Franka FER + Hand + Paxini：手部点（TCP 系，随开口变化）与臂连杆点（基座系）。"""

    ARM = [f"fer_joint{i}" for i in range(1, 8)]
    EE_LINKS = ["fer_hand", "fer_leftfinger", "fer_rightfinger", "paxini_left_pad", "paxini_right_pad"]
    FINGER_LINKS = ["fer_leftfinger", "fer_rightfinger", "paxini_left_pad", "paxini_right_pad"]
    ARM_LINKS = ["fer_link2", "fer_link3", "fer_link4", "fer_link5", "fer_link6", "fer_link7"]

    def __init__(self, urdf: Path, ee_spacing: float = 0.003, arm_spacing: float = 0.008) -> None:
        self.model = RobotCollisionModel(urdf, spacing=ee_spacing)
        self._arm_model = RobotCollisionModel(urdf, spacing=arm_spacing)
        self._ee_cache: Dict[Tuple[float, bool], np.ndarray] = {}

    def _values(self, q: Sequence[float], q_finger: float) -> Dict[str, float]:
        v = {n: float(x) for n, x in zip(self.ARM, q[:7])}
        v["fer_finger_joint1"] = float(q_finger)
        return v

    def _links_tcp(self, names: Sequence[str], q_finger: float) -> np.ndarray:
        """指定 link 的碰撞点在 TCP 系下的坐标（与臂构型无关）。"""
        from .franka_kin import fk_tcp

        q0 = np.zeros(7)
        q0[3], q0[5] = -1.5, 1.5
        T = self.model.link_transforms(self._values(q0, q_finger))
        T_inv = np.linalg.inv(fk_tcp(q0))
        pts = [self.model.link_points[n] @ (T_inv @ T[n])[:3, :3].T + (T_inv @ T[n])[:3, 3]
               for n in names if n in self.model.link_points]
        return np.concatenate(pts)

    def hand_points_tcp(self) -> np.ndarray:
        key = (0.0, False)
        if key not in self._ee_cache:
            self._ee_cache[key] = self._links_tcp(["fer_hand"], 0.04)
        return self._ee_cache[key]

    def finger_points_tcp(self, q_finger: float) -> np.ndarray:
        key = (round(float(q_finger), 5), True)
        if key not in self._ee_cache:
            self._ee_cache[key] = self._links_tcp(self.FINGER_LINKS, q_finger)
        return self._ee_cache[key]

    def arm_points(self, q: Sequence[float]) -> np.ndarray:
        return self._arm_model.points(self._values(q, 0.04), self.ARM_LINKS)
