"""URDF forward kinematics for placing tactile pads in the hand base frame."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if text is None:
        return np.asarray(default, dtype=float)
    result = np.fromstring(text, sep=" ", dtype=float)
    if result.shape != (3,):
        raise ValueError(f"Expected three numbers, got {text!r}")
    return result


def pose_from_xyz_rpy(xyz=(0.0, 0.0, 0.0), rpy=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Build a parent-to-child transform using URDF roll-pitch-yaw convention."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    transform[:3, 3] = xyz
    return transform


@dataclass(frozen=True)
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray


class URDFKinematics:
    def __init__(self, path: str | Path, base_link: str):
        root = ET.parse(path).getroot()
        self.links = {node.attrib["name"] for node in root.findall("link")}
        if base_link not in self.links:
            raise ValueError(f"Base link {base_link!r} is absent from URDF")
        self.base_link = base_link
        self.children: dict[str, list[Joint]] = {name: [] for name in self.links}
        for node in root.findall("joint"):
            kind = node.attrib["type"]
            if kind not in {"fixed", "revolute", "continuous", "prismatic"}:
                raise ValueError(f"Unsupported URDF joint type {kind!r}")
            origin_node = node.find("origin")
            origin = pose_from_xyz_rpy(
                _vector(origin_node.get("xyz") if origin_node is not None else None, (0, 0, 0)),
                _vector(origin_node.get("rpy") if origin_node is not None else None, (0, 0, 0)),
            )
            axis_node = node.find("axis")
            axis = _vector(axis_node.get("xyz") if axis_node is not None else None, (1, 0, 0))
            if np.linalg.norm(axis) == 0:
                raise ValueError(f"Joint {node.attrib['name']!r} has zero axis")
            joint = Joint(
                node.attrib["name"], kind, node.find("parent").attrib["link"],
                node.find("child").attrib["link"], origin, axis / np.linalg.norm(axis),
            )
            if joint.parent not in self.links or joint.child not in self.links:
                raise ValueError(f"Joint {joint.name!r} references an unknown link")
            self.children[joint.parent].append(joint)

    def forward(self, joint_positions: dict[str, float]) -> dict[str, np.ndarray]:
        """Return base-to-link transforms; joint angles use radians, lengths meters."""
        poses = {self.base_link: np.eye(4)}
        pending = [self.base_link]
        while pending:
            parent = pending.pop()
            for joint in self.children[parent]:
                if joint.child in poses:
                    raise ValueError(f"URDF has a cycle or duplicate child {joint.child!r}")
                transform = joint.origin.copy()
                if joint.kind != "fixed":
                    if joint.name not in joint_positions:
                        raise ValueError(f"Missing joint position {joint.name!r}")
                    value = float(joint_positions[joint.name])
                    motion = np.eye(4)
                    if joint.kind in {"revolute", "continuous"}:
                        motion[:3, :3] = Rotation.from_rotvec(joint.axis * value).as_matrix()
                    else:
                        motion[:3, 3] = joint.axis * value
                    transform = transform @ motion
                poses[joint.child] = poses[parent] @ transform
                pending.append(joint.child)
        return poses


@dataclass(frozen=True)
class SensorPad:
    link: str
    width: float
    length: float
    link_from_pad: np.ndarray
    spacing: float = 0.001
    corner_radius: float = 0.002

    @classmethod
    def from_dict(cls, data: dict) -> "SensorPad":
        pose = data.get("link_from_pad")
        if pose is None:
            pose = pose_from_xyz_rpy(data.get("xyz", (0, 0, 0)), data.get("rpy", (0, 0, 0)))
        else:
            pose = np.asarray(pose, dtype=float)
            if pose.shape != (4, 4):
                raise ValueError("link_from_pad must be a 4x4 matrix")
        return cls(
            link=data["link"], width=float(data["width"]), length=float(data["length"]),
            link_from_pad=pose, spacing=float(data.get("spacing", 0.001)),
            corner_radius=float(data.get("corner_radius", 0.002)),
        )

    def points_base(self, link_poses: dict[str, np.ndarray]) -> np.ndarray:
        from .geometry import sample_pad_surface, transform_points

        if self.link not in link_poses:
            raise ValueError(f"Pad link {self.link!r} is not reachable from the base")
        local = sample_pad_surface(
            self.width, self.length, spacing=self.spacing, corner_radius=self.corner_radius
        )
        return transform_points(link_poses[self.link] @ self.link_from_pad, local)
