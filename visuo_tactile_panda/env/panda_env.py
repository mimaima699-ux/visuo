"""
Panda + Paxini 仿真世界（PyBullet 后端）。

默认加载官方 frankarobotics/franka_description 生成的 FER+Hand+Paxini URDF
（见 scripts/prepare_franka_assets.py）。简化圆柱模型仅作回退。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base_env import BasePandaEnv
from .tactile_sensor import (
    PaxiniPX6AXSensor,
    PaxiniReading,
    build_dual_paxini_sensors,
    stack_readings,
)

# 包根目录
_PKG_ROOT = Path(__file__).resolve().parents[1]


def _load_yaml(path: Path):
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:
        if path.name == "default.yaml" or "default.yaml" in str(path):
            from configs.defaults import DEFAULT_CONFIG
            import copy
            return copy.deepcopy(DEFAULT_CONFIG)
        raise


def _as_T(pos: Sequence[float], orn_xyzw: Sequence[float]) -> np.ndarray:
    """位置 + 四元数 (x,y,z,w) → 4x4 齐次矩阵。"""
    try:
        import pybullet as p
    except ImportError as e:
        raise ImportError("需要安装 pybullet") from e
    R = np.array(p.getMatrixFromQuaternion(orn_xyzw), dtype=np.float64).reshape(3, 3)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(pos, dtype=np.float64)
    return T


@dataclass
class ObjectState:
    """仿真中物体的状态。"""

    name: str
    body_id: int
    pose: np.ndarray  # (4, 4) SE(3) 世界系
    symmetric: bool = False


class PandaEnv(BasePandaEnv):
    """
    Franka（官方 FER/Panda）手内视触觉仿真环境 — PyBullet。

    典型流程::

        env = PandaEnv(gui=True)
        env.reset(object_name="005_tomato_soup_can")
        env.grasp_object()
        for t in range(N):
            env.step_rotate_wrist(dtheta=0.02)
            obs = env.get_observations()
    """

    PAD_LINKS = {"left": "paxini_left_pad", "right": "paxini_right_pad"}

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = None,
        gui: Optional[bool] = None,
    ) -> None:
        if config is None:
            cfg_path = Path(config_path) if config_path else _PKG_ROOT / "configs" / "default.yaml"
            config = _load_yaml(cfg_path)
        self.cfg = config
        self.gui = bool(self.cfg["simulation"]["gui"] if gui is None else gui)
        self.timestep = float(self.cfg["simulation"]["timestep"])

        prefix = str(self.cfg.get("robot", {}).get("joint_prefix", "fer_"))
        self.ARM_JOINTS = [f"{prefix}joint{i}" for i in range(1, 8)]
        self.FINGER_JOINTS = [f"{prefix}finger_joint1", f"{prefix}finger_joint2"]

        self._client: Optional[int] = None
        self.robot_id: Optional[int] = None
        self.object_state: Optional[ObjectState] = None
        self._joint_name_to_idx: Dict[str, int] = {}
        self._link_name_to_idx: Dict[str, int] = {}
        self._arm_indices: List[int] = []
        self._finger_indices: List[int] = []

        tactile_cfg = self.cfg["tactile"]
        self.sensors: Dict[str, PaxiniPX6AXSensor] = build_dual_paxini_sensors(
            pad_size=tactile_cfg["pad_size"],
            thickness=tactile_cfg["pad_thickness"],
            taxel_spacing=tactile_cfg["taxel_spacing"],
            force_threshold=tactile_cfg["contact_force_threshold"],
            binary=True,
        )
        self._catalog = self._load_object_catalog()
        self._connect()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def _load_object_catalog(self) -> Dict[str, Any]:
        path = _PKG_ROOT / "assets" / "objects" / "ycb" / "object_catalog.yaml"
        data = _load_yaml(path)
        if data is None or "objects" not in data:
            # YAML 不可用时的最小目录回退
            return {
                "005_tomato_soup_can": {
                    "display_name": "Tomato Soup Can",
                    "symmetric": True,
                    "primitive": {"type": "cylinder", "radius": 0.033, "height": 0.1016},
                    "mass": 0.349,
                }
            }
        return data["objects"]

    def _resolve_urdf(self) -> str:
        """优先官方生成 URDF，缺失则回退简化模型。"""
        rel = self.cfg["robot"].get(
            "urdf",
            "assets/franka_panda/generated/fer_franka_hand_with_paxini.urdf",
        )
        path = _PKG_ROOT / rel
        if path.exists():
            return str(path.resolve())
        # 尝试自动生成
        gen = _PKG_ROOT / "assets" / "franka_panda" / "generated" / "fer_franka_hand_with_paxini.urdf"
        official = _PKG_ROOT / "assets" / "franka_panda" / "official_franka_description"
        if official.exists() and not gen.exists():
            try:
                from scripts.prepare_franka_assets import generate_urdf
                generate_urdf(robot="fer", ee="franka_hand")
            except Exception as e:
                print(f"[警告] 官方 URDF 生成失败: {e}")
        if gen.exists():
            return str(gen.resolve())
        fallback = _PKG_ROOT / "assets" / "franka_panda" / "panda_with_paxini.urdf"
        print(f"[警告] 使用简化 URDF 回退: {fallback}")
        return str(fallback.resolve())

    def _connect(self) -> None:
        import pybullet as p
        import pybullet_data

        mode = p.GUI if self.gui else p.DIRECT
        self._client = p.connect(mode)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(*self.cfg["simulation"]["gravity"])
        p.setTimeStep(self.timestep)
        p.setRealTimeSimulation(0)
        # 提高求解稳定性（官方细 mesh 更需要）
        p.setPhysicsEngineParameter(
            numSolverIterations=150,
            numSubSteps=4,
            erp=0.2,
            contactERP=0.2,
            frictionERP=0.2,
            physicsClientId=self._client,
        )

    def close(self) -> None:
        import pybullet as p
        if self._client is not None:
            p.disconnect(self._client)
            self._client = None

    def __enter__(self) -> "PandaEnv":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def reset(
        self,
        object_name: str = "005_tomato_soup_can",
        object_pose: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """重置世界：地面、机器人、目标物体。"""
        import pybullet as p

        p.resetSimulation(physicsClientId=self._client)
        p.setGravity(*self.cfg["simulation"]["gravity"], physicsClientId=self._client)
        p.setTimeStep(self.timestep, physicsClientId=self._client)
        p.setPhysicsEngineParameter(
            numSolverIterations=150,
            numSubSteps=4,
            physicsClientId=self._client,
        )
        p.loadURDF("plane.urdf", physicsClientId=self._client)

        urdf = self._resolve_urdf()
        base_pos = self.cfg["robot"]["base_position"]
        flags = p.URDF_USE_SELF_COLLISION | p.URDF_USE_INERTIA_FROM_FILE
        self.robot_id = p.loadURDF(
            urdf,
            basePosition=base_pos,
            useFixedBase=True,
            flags=flags,
            physicsClientId=self._client,
        )
        self._index_robot()
        # 若官方前缀关节名未命中，尝试旧版 panda_* 命名
        if not self._arm_indices:
            self.ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
            self.FINGER_JOINTS = ["panda_finger_joint1", "panda_finger_joint2"]
            self._arm_indices = [self._joint_name_to_idx[n] for n in self.ARM_JOINTS if n in self._joint_name_to_idx]
            self._finger_indices = [
                self._joint_name_to_idx[n] for n in self.FINGER_JOINTS if n in self._joint_name_to_idx
            ]
        self._set_arm_joints(self.cfg["robot"]["home_joints"])
        self._set_gripper(width=0.08)  # 张开

        if object_pose is None:
            # 默认放在夹爪前方；高度与物体半径匹配
            object_pose = np.eye(4)
            pos = self.cfg["robot"].get("grasp_object_position", [0.50, 0.0, 0.10])
            object_pose[:3, 3] = np.asarray(pos, dtype=np.float64)
        self.object_state = self._spawn_object(object_name, object_pose)

        # 稳定若干步
        for _ in range(50):
            p.stepSimulation(physicsClientId=self._client)

        return self.get_observations()

    def _index_robot(self) -> None:
        import pybullet as p

        assert self.robot_id is not None
        self._joint_name_to_idx.clear()
        self._link_name_to_idx.clear()
        n = p.getNumJoints(self.robot_id, physicsClientId=self._client)
        for i in range(n):
            info = p.getJointInfo(self.robot_id, i, physicsClientId=self._client)
            jname = info[1].decode("utf-8")
            lname = info[12].decode("utf-8")
            self._joint_name_to_idx[jname] = i
            self._link_name_to_idx[lname] = i
        self._arm_indices = [self._joint_name_to_idx[n] for n in self.ARM_JOINTS if n in self._joint_name_to_idx]
        self._finger_indices = [
            self._joint_name_to_idx[n] for n in self.FINGER_JOINTS if n in self._joint_name_to_idx
        ]
        if len(self._arm_indices) < 7:
            print(
                f"[警告] 仅匹配到 {len(self._arm_indices)} 个臂关节；"
                f"可用关节: {list(self._joint_name_to_idx.keys())[:20]}..."
            )

    # ------------------------------------------------------------------
    # 物体
    # ------------------------------------------------------------------
    def _spawn_object(self, name: str, pose: np.ndarray) -> ObjectState:
        import pybullet as p

        if name not in self._catalog:
            raise KeyError(f"未知物体: {name}，可选: {list(self._catalog)}")
        meta = self._catalog[name]
        prim = meta["primitive"]
        pos = pose[:3, 3].tolist()
        # 旋转矩阵 → 四元数
        orn = self._rotmat_to_quat(pose[:3, :3])

        if prim["type"] == "cylinder":
            col = p.createCollisionShape(
                p.GEOM_CYLINDER, radius=prim["radius"], height=prim["height"],
                physicsClientId=self._client,
            )
            vis = p.createVisualShape(
                p.GEOM_CYLINDER, radius=prim["radius"], length=prim["height"],
                rgbaColor=[0.9, 0.3, 0.2, 1.0], physicsClientId=self._client,
            )
        elif prim["type"] == "box":
            half = [0.5 * s for s in prim["size"]]
            col = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=half, physicsClientId=self._client,
            )
            vis = p.createVisualShape(
                p.GEOM_BOX, halfExtents=half, rgbaColor=[0.9, 0.75, 0.2, 1.0],
                physicsClientId=self._client,
            )
        else:
            raise ValueError(f"不支持的 primitive: {prim['type']}")

        body = p.createMultiBody(
            baseMass=float(meta.get("mass", 0.2)),
            baseCollisionShapeIndex=col,
            baseVisualShapeIndex=vis,
            basePosition=pos,
            baseOrientation=orn,
            physicsClientId=self._client,
        )
        return ObjectState(
            name=name, body_id=body, pose=pose.copy(),
            symmetric=bool(meta.get("symmetric", False)),
        )

    @staticmethod
    def _rotmat_to_quat(R: np.ndarray) -> List[float]:
        """旋转矩阵 → PyBullet 四元数 (x,y,z,w)。"""
        import pybullet as p
        # 用正交化后的 3x3 构造；PyBullet 需要四元数，这里用迹公式
        m = R.astype(np.float64)
        t = np.trace(m)
        if t > 0:
            s = 0.5 / np.sqrt(t + 1.0)
            w = 0.25 / s
            x = (m[2, 1] - m[1, 2]) * s
            y = (m[0, 2] - m[2, 0]) * s
            z = (m[1, 0] - m[0, 1]) * s
        else:
            if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
                s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
                w = (m[2, 1] - m[1, 2]) / s
                x = 0.25 * s
                y = (m[0, 1] + m[1, 0]) / s
                z = (m[0, 2] + m[2, 0]) / s
            elif m[1, 1] > m[2, 2]:
                s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
                w = (m[0, 2] - m[2, 0]) / s
                x = (m[0, 1] + m[1, 0]) / s
                y = 0.25 * s
                z = (m[1, 2] + m[2, 1]) / s
            else:
                s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
                w = (m[1, 0] - m[0, 1]) / s
                x = (m[0, 2] + m[2, 0]) / s
                y = (m[1, 2] + m[2, 1]) / s
                z = 0.25 * s
        return [float(x), float(y), float(z), float(w)]

    # ------------------------------------------------------------------
    # 控制 / FK
    # ------------------------------------------------------------------
    def _set_arm_joints(self, q: Sequence[float]) -> None:
        import pybullet as p
        assert self.robot_id is not None
        for idx, qi in zip(self._arm_indices, q):
            p.resetJointState(self.robot_id, idx, float(qi), physicsClientId=self._client)

    def _set_gripper(self, width: float) -> None:
        """设置夹爪开口宽度（两指合计，米）。每指行程 = width/2。"""
        import pybullet as p
        half = float(np.clip(width * 0.5, 0.0, 0.04))
        for idx in self._finger_indices:
            p.resetJointState(self.robot_id, idx, half, physicsClientId=self._client)

    def get_joint_positions(self) -> np.ndarray:
        import pybullet as p
        qs = []
        for idx in self._arm_indices + self._finger_indices:
            qs.append(p.getJointState(self.robot_id, idx, physicsClientId=self._client)[0])
        return np.asarray(qs, dtype=np.float64)

    def get_link_pose(self, link_name: str) -> np.ndarray:
        """返回 link 世界系 4x4 位姿。"""
        import pybullet as p
        if link_name not in self._link_name_to_idx:
            raise KeyError(f"未知 link: {link_name}")
        lid = self._link_name_to_idx[link_name]
        state = p.getLinkState(
            self.robot_id, lid, computeForwardKinematics=True,
            physicsClientId=self._client,
        )
        return _as_T(state[4], state[5])  # worldLinkFrame

    def get_pad_poses(self) -> Dict[str, np.ndarray]:
        return {
            "left": self.get_link_pose(self.PAD_LINKS["left"]),
            "right": self.get_link_pose(self.PAD_LINKS["right"]),
        }

    def get_object_pose(self) -> np.ndarray:
        import pybullet as p
        assert self.object_state is not None
        pos, orn = p.getBasePositionAndOrientation(
            self.object_state.body_id, physicsClientId=self._client,
        )
        T = _as_T(pos, orn)
        self.object_state.pose = T
        return T.copy()

    def set_arm_position_control(self, q: Sequence[float], max_force: float = 200.0) -> None:
        import pybullet as p
        for idx, qi in zip(self._arm_indices, q):
            p.setJointMotorControl2(
                self.robot_id, idx, p.POSITION_CONTROL,
                targetPosition=float(qi), force=max_force,
                physicsClientId=self._client,
            )

    def set_gripper_control(self, width: float, max_force: float = 50.0) -> None:
        import pybullet as p
        half = float(np.clip(width * 0.5, 0.0, 0.04))
        for idx in self._finger_indices:
            p.setJointMotorControl2(
                self.robot_id, idx, p.POSITION_CONTROL,
                targetPosition=half, force=max_force,
                physicsClientId=self._client,
            )

    # ------------------------------------------------------------------
    # 抓取与轨迹
    # ------------------------------------------------------------------
    def grasp_object(self, close_width: float = 0.02, lift_dz: float = 0.12) -> None:
        """简化抓取：闭合夹爪并抬升一段距离（关节空间近似）。"""
        import pybullet as p

        # 闭合
        self.set_gripper_control(close_width)
        for _ in range(80):
            p.stepSimulation(physicsClientId=self._client)

        # 抬升：微调 joint2 / joint4（演示用，非精确笛卡尔控制）
        q = self.get_joint_positions()[:7].copy()
        q[1] -= 0.15
        q[3] -= 0.10
        self.set_arm_position_control(q)
        for _ in range(120):
            p.stepSimulation(physicsClientId=self._client)

    def step_rotate_wrist(self, dtheta: float = 0.03) -> None:
        """绕腕关节 (joint7) 旋转，诱导视觉遮挡。"""
        import pybullet as p
        q = self.get_joint_positions()[:7].copy()
        q[6] += dtheta
        self.set_arm_position_control(q)
        self.set_gripper_control(0.02)
        p.stepSimulation(physicsClientId=self._client)

    def step(self, n: int = 1) -> None:
        import pybullet as p
        for _ in range(n):
            p.stepSimulation(physicsClientId=self._client)

    # ------------------------------------------------------------------
    # 触觉 / 观测
    # ------------------------------------------------------------------
    def _get_contacts_on_pad(self, pad_link_name: str) -> Tuple[List[np.ndarray], List[float]]:
        """查询物体与指定垫 link 的接触点。"""
        import pybullet as p
        assert self.object_state is not None and self.robot_id is not None
        lid = self._link_name_to_idx[pad_link_name]
        cps = p.getContactPoints(
            bodyA=self.robot_id, bodyB=self.object_state.body_id,
            linkIndexA=lid, physicsClientId=self._client,
        )
        positions, forces = [], []
        for c in cps:
            # c[6]=positionOnA, c[9]=normalForce
            positions.append(np.asarray(c[6], dtype=np.float64))
            forces.append(float(c[9]))
        return positions, forces

    def read_tactile(self) -> Dict[str, PaxiniReading]:
        """读取左右指触觉。"""
        poses = self.get_pad_poses()
        out: Dict[str, PaxiniReading] = {}
        for side, sensor in self.sensors.items():
            link = self.PAD_LINKS[side]
            positions, forces = self._get_contacts_on_pad(link)
            out[side] = sensor.map_contacts_to_taxels(
                T_world_pad=poses[side],
                contact_positions_world=positions,
                contact_forces=forces,
            )
        return out

    def get_observations(self) -> Dict[str, Any]:
        """汇总一帧观测：本体感觉、物体真值、触觉。"""
        tactile = self.read_tactile()
        stacked = stack_readings([tactile["left"], tactile["right"]])
        return {
            "q": self.get_joint_positions(),
            "T_pad_left": self.get_pad_poses()["left"],
            "T_pad_right": self.get_pad_poses()["right"],
            "object_pose_gt": self.get_object_pose(),
            "object_name": self.object_state.name if self.object_state else None,
            "object_symmetric": bool(self.object_state.symmetric) if self.object_state else False,
            "tactile": tactile,
            "tactile_stacked": stacked,
            "backend": "pybullet",
        }

    # ------------------------------------------------------------------
    # 多方位抓取 / IK / 几何触觉
    # ------------------------------------------------------------------
    def fix_object(self) -> None:
        """将物体固定在当前位姿（刚体、位姿不变）。"""
        import pybullet as p
        assert self.object_state is not None
        pos, orn = p.getBasePositionAndOrientation(
            self.object_state.body_id, physicsClientId=self._client,
        )
        p.changeDynamics(
            self.object_state.body_id, -1, mass=0.0, physicsClientId=self._client,
        )
        p.resetBasePositionAndOrientation(
            self.object_state.body_id, pos, orn, physicsClientId=self._client,
        )

    def _ee_link_index(self) -> int:
        for name in (
            "fer_hand_tcp", "panda_hand_tcp", "fer_link8", "panda_link8",
            "fer_hand", "panda_hand",
        ):
            if name in self._link_name_to_idx:
                return self._link_name_to_idx[name]
        return max(self._link_name_to_idx.values())

    def _movable_joint_indices(self) -> List[int]:
        import pybullet as p
        assert self.robot_id is not None
        out: List[int] = []
        n = p.getNumJoints(self.robot_id, physicsClientId=self._client)
        for i in range(n):
            jtype = p.getJointInfo(self.robot_id, i, physicsClientId=self._client)[2]
            if jtype in (p.JOINT_REVOLUTE, p.JOINT_PRISMATIC):
                out.append(i)
        return out

    def move_ee_pose(
        self,
        target_pos: Sequence[float],
        target_orn_xyzw: Sequence[float],
        steps: int = 120,
        max_force: float = 200.0,
        teleport: bool = False,
    ) -> bool:
        """PyBullet IK 将末端移到目标位姿。"""
        import pybullet as p
        assert self.robot_id is not None
        ee = self._ee_link_index()
        movable = self._movable_joint_indices()
        arm_set = set(self._arm_indices)
        q_sol = None
        for _ in range(8):
            q_sol = p.calculateInverseKinematics(
                self.robot_id,
                ee,
                targetPosition=list(target_pos),
                targetOrientation=list(target_orn_xyzw),
                maxNumIterations=200,
                residualThreshold=1e-5,
                physicsClientId=self._client,
            )
            # IK 返回值按「可动关节」顺序，不是 jointIndex
            for k, jidx in enumerate(movable):
                if k >= len(q_sol):
                    break
                if jidx in arm_set:
                    p.resetJointState(
                        self.robot_id, jidx, float(q_sol[k]),
                        physicsClientId=self._client,
                    )
        arm_q = []
        for jidx in self._arm_indices:
            if jidx in movable:
                k = movable.index(jidx)
                arm_q.append(float(q_sol[k]))
            else:
                arm_q.append(0.0)
        if teleport:
            self._set_arm_joints(arm_q)
            for _ in range(10):
                p.stepSimulation(physicsClientId=self._client)
        else:
            self.set_arm_position_control(arm_q, max_force=max_force)
            for _ in range(steps):
                p.stepSimulation(physicsClientId=self._client)
        return True

    def open_gripper(self, width: float = 0.08, steps: int = 40) -> None:
        import pybullet as p
        self.set_gripper_control(width)
        for _ in range(steps):
            p.stepSimulation(physicsClientId=self._client)

    def close_gripper(self, width: float = 0.01, steps: int = 80) -> None:
        import pybullet as p
        self.set_gripper_control(width)
        for _ in range(steps):
            p.stepSimulation(physicsClientId=self._client)

    def read_tactile_geometric(
        self,
        contact_threshold: float = 3e-4,
        band: float = 1e-4,
    ) -> Dict[str, Any]:
        """
        刚性接触模型生成二值阵列（仿真信号）；建图算法本身不使用物体模型。
        """
        from sensors.rigid_contact import primitive_sdf, rigid_contact_activation

        assert self.object_state is not None
        prim = self._catalog[self.object_state.name]["primitive"]
        T_ow = np.linalg.inv(self.get_object_pose())
        poses = self.get_pad_poses()
        out: Dict[str, PaxiniReading] = {}

        for side, sensor in self.sensors.items():
            pts_w = sensor.taxel_points_world(poses[side])
            pts_o = (T_ow @ np.c_[pts_w, np.ones(len(pts_w))].T).T[:, :3]
            mask_b, _ = rigid_contact_activation(
                primitive_sdf(pts_o, prim), touch_tol=contact_threshold, band=band
            )
            act = mask_b.astype(np.float64)
            forces = act * 1.0
            mask = act > 0
            out[side] = PaxiniReading(
                activations=act,
                forces=forces,
                contact_points_world=pts_w,
                contact_mask=mask,
                pad_name=sensor.pad_name,
            )
        stacked = stack_readings([out["left"], out["right"]])
        return {
            "tactile": out,
            "tactile_stacked": stacked,
            "T_pad_left": poses["left"],
            "T_pad_right": poses["right"],
        }
