"""
场景物体（线夹 + 障碍物）的平行夹爪抓取规划。

几何约定（TCP 系，franka_kin.fk_tcp）：
  z = 接近方向（手掌 → 指尖），y = 闭合轴（左指在 +y），pad 中心 = TCP；
  左/右传感面中心 = (0, ±(q - 0.004), 0)，q 为单指开口（关节值）。

物体系：线夹厚度沿 Y（夹持闭合轴固定为 ±Y），接近方向在 XZ 平面内：
  b(θ) = (cosθ, 0, sinθ) 为 TCP → 手掌方向，z_tcp = -b，y_tcp = σ·Y。

流程：
  1. 沿 ±Y 射线求线夹两侧外轮廓高度图 H+(X,Z)、H-(X,Z)
  2. 枚举 (θ, TCP 的 XZ 位置)：手指覆盖区的最外点决定闭合量与对中 y，
     传感面内距最外点 band 以内的触元即预测接触；两侧接触都足够才保留
  3. 按“得分 + 接触位置/方位多样性”贪心挑选，逐个检查（碰撞体取自 URDF，与 PhysX 一致）：
     手掌/手指在接近路径各状态与障碍物、线夹不干涉 → 全位姿 IK → 臂连杆避障
  4. 抓取之间的转移：关节空间 RRT-Connect
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .franka_kin import Q_LOWER, Q_UPPER, fk_tcp, ik_tcp


def _default_urdf():
    from pathlib import Path

    return Path(__file__).resolve().parents[1] / "assets" / "franka_panda" / "generated" / "fer_franka_hand_with_paxini.urdf"


@dataclass
class GripperModel:
    """传感面与手指在闭合方向投影区（TCP 系，单位 m）；碰撞用 URDF 碰撞几何。"""

    pad_half: float = 0.0095  # 20×20 触元、间距 1mm：中心坐标 ±9.5mm
    pad_spacing: float = 0.001
    face_inset: float = 0.004  # 传感面 y = q - face_inset
    finger_half_x: float = 0.011  # 指垫碰撞盒 22mm 宽
    finger_z: Tuple[float, float] = (-0.045, 0.018)  # 手指 + 指垫碰撞体沿接近方向范围
    q_open: float = 0.04

    def pad_offsets(self) -> np.ndarray:
        """传感面触元在 TCP 系 (x, z) 坐标 (K, 2)。"""
        n = int(round(2 * self.pad_half / self.pad_spacing)) + 1
        g = np.linspace(-self.pad_half, self.pad_half, n)
        xx, zz = np.meshgrid(g, g, indexing="ij")
        return np.c_[xx.ravel(), zz.ravel()]

    def footprint_offsets(self, step: float = 0.001) -> np.ndarray:
        """手指（含垫）在闭合方向的投影区 (x, z) 采样。"""
        xs = np.arange(-self.finger_half_x, self.finger_half_x + 1e-9, step)
        zs = np.arange(self.finger_z[0], self.finger_z[1] + 1e-9, step)
        xx, zz = np.meshgrid(xs, zs, indexing="ij")
        return np.c_[xx.ravel(), zz.ravel()]


@dataclass
class GraspCandidate:
    theta: float
    tcp_xz: np.ndarray  # TCP 原点在物体系 (X, Z)
    y_center: float  # TCP 原点物体系 Y（两侧对中）
    q_close: float  # 两侧刚接触时的单指开口
    n_pos: int  # +Y 侧预测接触触元数
    n_neg: int
    c_pos: np.ndarray  # +Y 侧接触触元中心 (X, Z)
    c_neg: np.ndarray

    @property
    def score(self) -> int:
        return self.n_pos + self.n_neg

    def T_obj_tcp(self, sigma: int = 1) -> np.ndarray:
        b = np.array([np.cos(self.theta), 0.0, np.sin(self.theta)])
        z = -b
        y = np.array([0.0, float(sigma), 0.0])
        x = np.cross(y, z)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, y, z])
        T[:3, 3] = [self.tcp_xz[0], self.y_center, self.tcp_xz[1]]
        return T


@dataclass
class GraspPlan:
    cand: GraspCandidate
    sigma: int
    T_world_tcp: np.ndarray
    approach_q: List[np.ndarray]  # 远 → 抓取位（沿接近方向的直线）
    approach_d: List[float]
    info: Dict = field(default_factory=dict)

    @property
    def q_grasp(self) -> np.ndarray:
        return self.approach_q[-1]

    @property
    def q_far(self) -> np.ndarray:
        return self.approach_q[0]


class SceneGraspPlanner:
    def __init__(
        self,
        asset,
        robot=None,
        gripper: Optional[GripperModel] = None,
        band: float = 1.0e-4,
        min_taxels: int = 12,
        map_step: float = 2.5e-4,
        approach_d: Sequence[float] = (0.16, 0.12, 0.08, 0.06, 0.04, 0.03, 0.02, 0.01, 0.0),
        clr_hand: float = 2.0e-3,
        clr_finger: float = 1.0e-3,
        clr_target_hand: float = 1.5e-3,
        clr_arm: float = 4.0e-3,
        verbose: bool = True,
    ) -> None:
        from .robot_geometry import FrankaCollision

        self.asset = asset
        self.robot = robot or FrankaCollision(_default_urdf())
        self.g = gripper or GripperModel()
        self.band = float(band)
        self.min_taxels = int(min_taxels)
        self.approach_d = [float(d) for d in approach_d]
        self.clr_hand = clr_hand
        self.clr_finger = clr_finger
        self.clr_target_hand = clr_target_hand
        self.clr_arm = clr_arm
        self.verbose = verbose
        self._build_height_maps(map_step)
        self._pad = self.g.pad_offsets()
        self._foot = self.g.footprint_offsets()
        self._hand_pts = self.robot.hand_points_tcp()
        self._obs_parts = list(asset.obstacles)
        self._transit_pts: Optional[np.ndarray] = None

    # ------------------------------------------------------------------
    # 线夹侧面高度图
    # ------------------------------------------------------------------
    def _build_height_maps(self, step: float) -> None:
        import trimesh

        mesh = trimesh.util.concatenate([p.mesh for p in self.asset.targets])
        lo, hi = mesh.bounds
        xs = np.arange(lo[0] - step, hi[0] + 2 * step, step)
        zs = np.arange(lo[2] - step, hi[2] + 2 * step, step)
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        y0 = hi[1] + 0.02
        orig = np.c_[X.ravel(), np.full(X.size, y0), Z.ravel()]
        dirs = np.tile([0.0, -1.0, 0.0], (len(orig), 1))
        # trimesh 几何容差为绝对量，按毫米求交更稳
        mesh.apply_scale(1000.0)
        loc, ray_idx, _ = mesh.ray.intersects_location(orig * 1000.0, dirs, multiple_hits=True)
        loc = loc * 1e-3
        hp = np.full(len(orig), -np.inf)
        hm = np.full(len(orig), np.inf)
        np.maximum.at(hp, ray_idx, loc[:, 1])
        np.minimum.at(hm, ray_idx, loc[:, 1])
        self._hx0, self._hz0, self._hstep = xs[0], zs[0], step
        self._Hp = hp.reshape(X.shape)
        self._Hm = hm.reshape(X.shape)
        self._target_lo, self._target_hi = lo, hi

    def _lookup(self, H: np.ndarray, xz: np.ndarray, fill: float) -> np.ndarray:
        ix = np.rint((xz[..., 0] - self._hx0) / self._hstep).astype(np.int64)
        iz = np.rint((xz[..., 1] - self._hz0) / self._hstep).astype(np.int64)
        ok = (ix >= 0) & (ix < H.shape[0]) & (iz >= 0) & (iz < H.shape[1])
        out = np.full(ix.shape, fill)
        out[ok] = H[ix[ok], iz[ok]]
        return out

    # ------------------------------------------------------------------
    # 接触预测
    # ------------------------------------------------------------------
    @staticmethod
    def _axes_xz(theta: float) -> Tuple[np.ndarray, np.ndarray]:
        """TCP x、z 轴在物体 XZ 平面内的分量（x 轴对 σ 对称，取 σ=+1）。"""
        e_x = np.array([-np.sin(theta), np.cos(theta)])
        e_z = np.array([-np.cos(theta), -np.sin(theta)])
        return e_x, e_z

    def candidates_for_theta(self, theta: float, step: float = 0.002, margin: float = 0.008) -> List[GraspCandidate]:
        e_x, e_z = self._axes_xz(theta)
        lo, hi = self._target_lo, self._target_hi
        us = np.arange(lo[0] - margin, hi[0] + margin + 1e-9, step)
        ws = np.arange(lo[2] - margin, hi[2] + margin + 1e-9, step)
        U, W = np.meshgrid(us, ws, indexing="ij")
        P = np.c_[U.ravel(), W.ravel()]  # (N, 2)

        def world(off):
            return P[:, None, :] + off[:, 0, None] * e_x + off[:, 1, None] * e_z

        foot = world(self._foot)
        fp = self._lookup(self._Hp, foot, -np.inf).max(axis=1)
        fm = self._lookup(self._Hm, foot, np.inf).min(axis=1)
        valid = np.isfinite(fp) & np.isfinite(fm)
        if not np.any(valid):
            return []
        P, fp, fm = P[valid], fp[valid], fm[valid]
        pad = P[:, None, :] + self._pad[:, 0, None] * e_x + self._pad[:, 1, None] * e_z
        hp = self._lookup(self._Hp, pad, -np.inf)
        hm = self._lookup(self._Hm, pad, np.inf)
        mp = hp >= fp[:, None] - self.band
        mm = hm <= fm[:, None] + self.band
        n_p, n_m = mp.sum(1), mm.sum(1)
        q_close = 0.5 * (fp - fm) + self.g.face_inset
        keep = (np.minimum(n_p, n_m) >= self.min_taxels) & (q_close < self.g.q_open - 0.002)
        out = []
        for i in np.flatnonzero(keep):
            out.append(
                GraspCandidate(
                    theta=float(theta),
                    tcp_xz=P[i].copy(),
                    y_center=float(0.5 * (fp[i] + fm[i])),
                    q_close=float(q_close[i]),
                    n_pos=int(n_p[i]),
                    n_neg=int(n_m[i]),
                    c_pos=pad[i][mp[i]].mean(axis=0),
                    c_neg=pad[i][mm[i]].mean(axis=0),
                )
            )
        return out

    def refine(self, cand: GraspCandidate, iters: int = 3) -> Optional[GraspCandidate]:
        """用精确 SDF 在两侧传感面处求间隙并对中 y，重算闭合量与预测接触（与仿真触觉同一模型）。"""
        e_x, e_z = self._axes_xz(cand.theta)
        xz = cand.tcp_xz + self._pad[:, 0, None] * e_x + self._pad[:, 1, None] * e_z
        y_c = cand.y_center
        half = cand.q_close - self.g.face_inset + 5e-4  # 传感面到中心距离，起始略张开
        for _ in range(iters):
            pp = np.c_[xz[:, 0], np.full(len(xz), y_c + half), xz[:, 1]]
            pm = np.c_[xz[:, 0], np.full(len(xz), y_c - half), xz[:, 1]]
            phi_p = self.asset.target_sdf(pp)
            phi_m = self.asset.target_sdf(pm)
            dp, dm = float(phi_p.min()), float(phi_m.min())
            y_c += 0.5 * (dp - dm)
            half -= 0.5 * (dp + dm)
        if not (np.isfinite(dp) and np.isfinite(dm)) or max(abs(dp - dm), abs(dp + dm)) > 2e-4:
            # 未收敛时再按最终 y_c / half 评估一次
            pp = np.c_[xz[:, 0], np.full(len(xz), y_c + half), xz[:, 1]]
            pm = np.c_[xz[:, 0], np.full(len(xz), y_c - half), xz[:, 1]]
            phi_p, phi_m = self.asset.target_sdf(pp), self.asset.target_sdf(pm)
        mp = phi_p <= phi_p.min() + self.band
        mm = phi_m <= phi_m.min() + self.band
        if min(mp.sum(), mm.sum()) < self.min_taxels:
            return None
        return GraspCandidate(
            theta=cand.theta, tcp_xz=cand.tcp_xz, y_center=float(y_c),
            q_close=float(half + self.g.face_inset), n_pos=int(mp.sum()), n_neg=int(mm.sum()),
            c_pos=xz[mp].mean(axis=0), c_neg=xz[mm].mean(axis=0),
        )

    def enumerate_candidates(self, thetas: Sequence[float]) -> List[GraspCandidate]:
        out: List[GraspCandidate] = []
        for th in thetas:
            out.extend(self.candidates_for_theta(float(th)))
        return out

    # ------------------------------------------------------------------
    # 干涉检查（物体系）
    # ------------------------------------------------------------------
    def _obstacle_clear(self, pts: np.ndarray, clearance: float) -> bool:
        if not self._obs_parts or len(pts) == 0:
            return True
        grid = self.asset.obstacle_grid
        phi = self.asset.obstacle_sdf(pts)
        if np.any(phi < -grid.pitch):
            return False
        near = pts[phi < clearance + 1.5 * grid.pitch]
        if len(near) == 0:
            return True
        for part in self._obs_parts:
            lo, hi = part.mesh.bounds
            sel = np.all((near >= lo - clearance) & (near <= hi + clearance), axis=1)
            if np.any(sel) and np.any(part.exact_sdf(near[sel]) < clearance):
                return False
        return True

    def _finger_points(self, q: float) -> np.ndarray:
        return self.robot.finger_points_tcp(q)

    @staticmethod
    def _xf(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
        return pts @ T[:3, :3].T + T[:3, 3]

    def prefilter(self, cands: List[GraspCandidate], batch: int = 256) -> np.ndarray:
        """只用 SDF 网格、宽松阈值对所有候选做批量粗筛（精查仍由 gripper_clear 完成）。"""
        og, tg = self.asset.obstacle_grid, self.asset.target_grid
        keep = np.ones(len(cands), dtype=bool)
        # 取精查点集的子集：粗筛淘汰的候选精查一定不过
        hand = self._hand_pts[::3]
        fingers = self._finger_points(self.g.q_open)[::3]
        d_states = sorted(set([0.0, 0.04, max(self.approach_d)]))
        for s in range(0, len(cands), batch):
            sub = cands[s : s + batch]
            Ts = np.stack([c.T_obj_tcp(1) for c in sub])
            R, t, b = Ts[:, :3, :3], Ts[:, :3, 3], -Ts[:, :3, 2]
            ok = np.ones(len(sub), dtype=bool)
            Rt = R.transpose(0, 2, 1)
            for d in d_states:
                o = t + d * b
                ph = np.matmul(hand[None], Rt) + o[:, None, :]
                pf = np.matmul(fingers[None], Rt) + o[:, None, :]
                ok &= og.query(ph.reshape(-1, 3)).reshape(len(sub), -1).min(1) > self.clr_hand - og.pitch
                ok &= og.query(pf.reshape(-1, 3)).reshape(len(sub), -1).min(1) > self.clr_finger - og.pitch
                ok &= tg.query(ph.reshape(-1, 3)).reshape(len(sub), -1).min(1) > self.clr_target_hand - tg.pitch
            for j, c in enumerate(sub):
                if ok[j]:
                    pc = self._xf(Ts[j], self._finger_points(c.q_close)[::3])
                    ok[j] = og.query(pc).min() > self.clr_finger - og.pitch
            keep[s : s + batch] = ok
        return keep

    def gripper_clear(self, cand: GraspCandidate) -> Tuple[bool, str]:
        """接近路径（张开）各状态 + 抓取位（闭合）手部不碰障碍物、手掌不碰线夹。"""
        T0 = cand.T_obj_tcp(1)
        b = -T0[:3, 2]
        open_f = self._finger_points(self.g.q_open)
        close_f = self._finger_points(cand.q_close)
        if not self._obstacle_clear(self._xf(T0, close_f), self.clr_finger):
            return False, "闭合手指碰障碍"
        for d in sorted(self.approach_d):
            T = T0.copy()
            T[:3, 3] = T0[:3, 3] + d * b
            hand = self._xf(T, self._hand_pts)
            if np.any(self.asset.target_grid.query(hand) < self.clr_target_hand):
                return False, f"手掌碰线夹 d={d:.2f}"
            if not self._obstacle_clear(hand, self.clr_hand):
                return False, f"手掌碰障碍 d={d:.2f}"
            fo = self._xf(T, open_f)
            if np.any(self.asset.target_grid.query(fo) < self.clr_finger):
                return False, f"张开手指碰线夹 d={d:.2f}"
            if not self._obstacle_clear(fo, self.clr_finger):
                return False, f"张开手指碰障碍 d={d:.2f}"
        return True, ""

    def arm_clear(self, q: np.ndarray, T_obj_world: np.ndarray, clearance: Optional[float] = None) -> bool:
        """臂连杆 2–7 的 URDF 碰撞体不碰障碍物和线夹。"""
        clr = self.clr_arm if clearance is None else clearance
        pts = self._xf(T_obj_world, self.robot.arm_points(q))
        if np.any(self.asset.target_grid.query(pts) < clr):
            return False
        return self._obstacle_clear(pts, clr)

    def config_clear(self, q: np.ndarray, T_obj_world: np.ndarray, clearance: float = 0.006) -> bool:
        """转移运动用：稀疏手部点 + 较大余量，比抓取精查快一个量级。"""
        if self._transit_pts is None:
            self._transit_pts = np.concatenate([self._hand_pts[::3], self._finger_points(self.g.q_open)[::3]])
        T = T_obj_world @ fk_tcp(q)
        pts = self._xf(T, self._transit_pts)
        if np.any(self.asset.obstacle_sdf(pts) < clearance) or np.any(self.asset.target_grid.query(pts) < clearance):
            return False
        arm = self._xf(T_obj_world, self.robot.arm_points(q))
        return bool(np.all(self.asset.obstacle_sdf(arm) > clearance) and np.all(self.asset.target_grid.query(arm) > clearance))

    def joint_motion_clear(self, qa, qb, T_obj_world: np.ndarray, res: float = 0.04) -> bool:
        qa, qb = np.asarray(qa), np.asarray(qb)
        n = max(2, int(np.ceil(np.max(np.abs(qb - qa)) / res)) + 1)
        return all(self.config_clear((1 - s) * qa + s * qb, T_obj_world) for s in np.linspace(0.0, 1.0, n))

    def plan_transit(self, qa, qb, T_obj_world: np.ndarray, max_iters: int = 1500,
                     step: float = 0.25, seed: int = 0) -> Optional[List[np.ndarray]]:
        """关节空间 RRT-Connect + 捷径平滑；返回含起止点的路点列表，失败 None。"""
        qa = np.asarray(qa, dtype=np.float64)[:7]
        qb = np.asarray(qb, dtype=np.float64)[:7]
        if self.joint_motion_clear(qa, qb, T_obj_world):
            return [qa, qb]
        rng = np.random.default_rng(seed)
        lo, hi = Q_LOWER + 0.05, Q_UPPER - 0.05
        trees = [([qa], [-1]), ([qb], [-1])]

        def nearest(tree, q):
            return int(np.argmin(np.linalg.norm(np.asarray(tree[0]) - q, axis=1)))

        def extend(tree, q_to):
            i = nearest(tree, q_to)
            q_from = tree[0][i]
            d = q_to - q_from
            n = np.linalg.norm(d)
            q_new = q_to if n <= step else q_from + d * (step / n)
            if not self.joint_motion_clear(q_from, q_new, T_obj_world):
                return None, False
            tree[0].append(q_new)
            tree[1].append(i)
            return len(tree[0]) - 1, n <= step

        def branch(tree, i):
            out = []
            while i >= 0:
                out.append(tree[0][i])
                i = tree[1][i]
            return out

        for it in range(max_iters):
            q_rand = qb if rng.random() < 0.1 else rng.uniform(lo, hi)
            a, b = trees if it % 2 == 0 else trees[::-1]
            ia, _ = extend(a, q_rand)
            if ia is None:
                continue
            target = a[0][ia]
            while True:
                ib, reached = extend(b, target)
                if ib is None:
                    break
                if reached:
                    pa, pb = branch(a, ia), branch(b, ib)
                    path = pa[::-1] + pb[1:] if a is trees[0] else pb[::-1] + pa[1:]
                    return self._shortcut(path, T_obj_world, rng)
        return None

    def _shortcut(self, path: List[np.ndarray], T_obj_world: np.ndarray, rng, rounds: int = 60) -> List[np.ndarray]:
        path = list(path)
        for _ in range(rounds):
            if len(path) <= 2:
                break
            i, j = sorted(rng.choice(len(path), 2, replace=False))
            if j - i > 1 and self.joint_motion_clear(path[i], path[j], T_obj_world):
                path = path[: i + 1] + path[j:]
        return path

    # ------------------------------------------------------------------
    # IK + 路径
    # ------------------------------------------------------------------
    @staticmethod
    def _limits_ok(q: np.ndarray, margin: float = 0.05) -> bool:
        return bool(np.all(q > Q_LOWER + margin) and np.all(q < Q_UPPER - margin))

    def _solve_path(self, cand: GraspCandidate, sigma: int, T_world_obj: np.ndarray,
                    seeds: Sequence[np.ndarray]) -> Optional[GraspPlan]:
        T_obj_world = np.linalg.inv(T_world_obj)
        T_g = T_world_obj @ cand.T_obj_tcp(sigma)
        b = -T_g[:3, 2]
        # 腕心（法兰向后）离肩部过远则必然无解
        wrist = T_g[:3, 3] + 0.21 * b
        if np.linalg.norm(wrist - np.array([0.0, 0.0, 0.333])) > 0.80:
            return None
        best = None
        for seed in seeds:
            if best is not None:
                break
            qg = ik_tcp(T_g, seed, iters=200)
            if qg is None or not self._limits_ok(qg):
                continue
            path = [qg]
            ok = True
            for d in sorted(self.approach_d)[1:]:
                T = T_g.copy()
                T[:3, 3] = T_g[:3, 3] + d * b
                q = ik_tcp(T, path[-1], iters=150)
                if q is None or not self._limits_ok(q) or np.max(np.abs(q - path[-1])) > 0.35:
                    ok = False
                    break
                path.append(q)
            if not ok or not all(self.arm_clear(q, T_obj_world) for q in path):
                continue
            cost = float(np.linalg.norm(path[-1] - seeds[0]))
            if best is None or cost < best[0]:
                best = (cost, path)
        if best is None:
            return None
        path = best[1][::-1]
        return GraspPlan(cand=cand, sigma=sigma, T_world_tcp=T_g, approach_q=path,
                         approach_d=sorted(self.approach_d, reverse=True))

    @staticmethod
    def _seeds(q_home: np.ndarray) -> List[np.ndarray]:
        seeds = [q_home.copy()]
        for dq6 in (np.pi / 2, -np.pi / 2, np.pi, -np.pi):
            s = q_home.copy()
            s[6] = np.clip(s[6] + dq6, Q_LOWER[6] + 0.1, Q_UPPER[6] - 0.1)
            seeds.append(s)
        for dq in ((0.3, 0.3), (-0.3, -0.3)):
            s = q_home.copy()
            s[1] += dq[0]
            s[3] += dq[1]
            seeds.append(np.clip(s, Q_LOWER + 0.1, Q_UPPER - 0.1))
        return seeds

    # ------------------------------------------------------------------
    def plan(
        self,
        n_grasps: int,
        T_world_obj: np.ndarray,
        q_home: Sequence[float],
        theta_step_deg: float = 10.0,
        max_checks: int = 400,
    ) -> List[GraspPlan]:
        q_home = np.asarray(q_home, dtype=np.float64)[:7]
        thetas = np.radians(np.arange(0.0, 360.0, theta_step_deg))
        cands = self.enumerate_candidates(thetas)
        n_all = len(cands)
        if cands:
            cands = [c for c, k in zip(cands, self.prefilter(cands)) if k]
        if self.verbose:
            print(f"[规划] 有双侧接触的候选 {n_all} 个（θ 步长 {theta_step_deg:.0f}°），粗筛无干涉 {len(cands)} 个")
        if not cands:
            return []
        feat = np.array(
            [np.r_[c.c_pos / 0.01, c.c_neg / 0.01, 1.5 * np.cos(c.theta), 1.5 * np.sin(c.theta)] for c in cands]
        )
        score = np.array([c.score for c in cands], dtype=np.float64)
        score_n = score / score.max()
        alive = np.ones(len(cands), dtype=bool)
        chosen: List[GraspPlan] = []
        chosen_idx: List[int] = []
        seeds = self._seeds(q_home)
        # 先试与 home 姿态闭合轴同向的 σ（腕部少转）
        y_home = fk_tcp(q_home)[:3, 1]
        sigma_order = (1, -1) if float(T_world_obj[:3, 1] @ y_home) >= 0 else (-1, 1)
        reasons: Dict[str, int] = {}
        checks = 0
        while len(chosen) < n_grasps and alive.any() and checks < max_checks:
            if chosen_idx:
                dmin = np.min(np.linalg.norm(feat[:, None, :] - feat[None, chosen_idx, :], axis=2), axis=1)
                key = np.minimum(dmin, 3.0) * (0.4 + 0.6 * score_n)
            else:
                key = score_n.copy()
            key[~alive] = -np.inf
            i = int(np.argmax(key))
            alive[i] = False
            checks += 1
            c = self.refine(cands[i])
            if c is None:
                reasons["精确接触不足"] = reasons.get("精确接触不足", 0) + 1
                continue
            ok, why = self.gripper_clear(c)
            if not ok:
                reasons[why.split(" d=")[0]] = reasons.get(why.split(" d=")[0], 0) + 1
                continue
            plan = None
            for sigma in sigma_order:
                plan = self._solve_path(c, sigma, T_world_obj, seeds)
                if plan is not None:
                    break
            if plan is None:
                reasons["IK/臂避障无解"] = reasons.get("IK/臂避障无解", 0) + 1
                continue
            plan.info = {"score": c.score, "n_pos": c.n_pos, "n_neg": c.n_neg}
            chosen.append(plan)
            chosen_idx.append(i)
            # 与已选几乎相同的候选不再考虑
            dup = np.linalg.norm(feat - feat[i], axis=1) < 0.3
            alive &= ~dup
            if self.verbose:
                print(f"[规划] #{len(chosen)} θ={np.degrees(c.theta):5.0f}° σ={plan.sigma:+d} "
                      f"TCP(obj)=({c.tcp_xz[0]*1e3:+.1f}, {c.y_center*1e3:+.1f}, {c.tcp_xz[1]*1e3:+.1f})mm "
                      f"预测接触 +Y={c.n_pos} -Y={c.n_neg} 闭合 q={c.q_close*1e3:.1f}mm")
        if self.verbose:
            print(f"[规划] 检查 {checks} 个，选中 {len(chosen)} 个；淘汰原因 {reasons}")
        return chosen
