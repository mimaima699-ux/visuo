"""
视触觉因子图求解器。

优先使用 Meta Theseus + Levenberg-Marquardt；
若 Theseus 不可用，则回退到纯 PyTorch 阻尼 Gauss-Newton。
目标频率：15–30 Hz（GPU 批处理）。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple

import numpy as np
import torch

from .factors import (
    TheseusFactorFactory,
    WelschLoss,
    penetration_residual,
    se3_exp,
    tactile_pull_residual,
    visual_residual,
)
from .sdf_utils import DifferentiableSDF, ObjectSDF


class EstimatorMode(str, Enum):
    """消融实验模式。"""
    VIS = "vis"                  # 纯视觉
    VIS_PEN = "vis_pen"          # 视觉 + 非穿透
    VIS_TAC_PEN = "vis_tac_pen"  # 完整视触觉


@dataclass
class SolverConfig:
    damping: float = 0.02
    max_iterations: int = 15
    welsch_c: float = 1.0
    weight_vis: float = 1.0
    weight_tac: float = 10.0
    weight_pen: float = 50.0
    device: str = "cpu"
    step_size: float = 1.0
    tol: float = 1e-6


@dataclass
class SolveResult:
    pose: np.ndarray  # (4, 4)
    cost: float
    iterations: int
    backend: str
    success: bool


class VisuoTactilePoseEstimator:
    """
    手内视触觉 6D 位姿估计器。

    Example::

        est = VisuoTactilePoseEstimator(sdf, mode="vis_tac_pen")
        result = est.solve(
            xi_init=T0,
            zeta=T_vis,
            contact_points=pts,
            activations=y,
        )
    """

    def __init__(
        self,
        sdf: ObjectSDF,
        mode: str = "vis_tac_pen",
        config: Optional[SolverConfig] = None,
    ) -> None:
        self.mode = EstimatorMode(mode)
        self.cfg = config or SolverConfig()
        self.device = torch.device(
            self.cfg.device if (self.cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.diff_sdf = DifferentiableSDF(sdf, device=self.device)
        self.welsch = WelschLoss(c=self.cfg.welsch_c)
        self._factory = TheseusFactorFactory(
            sdf=self.diff_sdf,
            welsch_c=self.cfg.welsch_c,
            weight_vis=self.cfg.weight_vis,
            weight_tac=self.cfg.weight_tac,
            weight_pen=self.cfg.weight_pen,
        )
        self._use_theseus = self._factory.th is not None
        # 跟踪状态缓存
        self._last_pose: Optional[torch.Tensor] = None

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def reset(self, xi_init: Optional[np.ndarray] = None) -> None:
        if xi_init is None:
            self._last_pose = None
        else:
            self._last_pose = torch.as_tensor(
                xi_init, dtype=torch.float32, device=self.device,
            ).unsqueeze(0)

    def solve(
        self,
        xi_init: np.ndarray,
        zeta: Optional[np.ndarray],
        contact_points: np.ndarray,
        activations: np.ndarray,
        vision_valid: bool = True,
    ) -> SolveResult:
        """
        单帧求解。

        Args:
            xi_init: (4, 4) 初值（通常为上一帧结果）
            zeta: (4, 4) 视觉观测；若 vision_valid=False 可传 None
            contact_points: (K, 3) 世界系触元点
            activations: (K,) 接触激活
            vision_valid: 视觉是否有效（遮挡丢弃时为 False）
        """
        xi = torch.as_tensor(xi_init, dtype=torch.float32, device=self.device)
        if xi.dim() == 2:
            xi = xi.unsqueeze(0)
        pts = torch.as_tensor(contact_points, dtype=torch.float32, device=self.device)
        act = torch.as_tensor(activations, dtype=torch.float32, device=self.device)

        if zeta is not None and vision_valid:
            zeta_t = torch.as_tensor(zeta, dtype=torch.float32, device=self.device)
            if zeta_t.dim() == 2:
                zeta_t = zeta_t.unsqueeze(0)
        else:
            # 无视觉时用初值作弱先验
            zeta_t = xi.clone()
            vision_valid = False

        include_tac = self.mode == EstimatorMode.VIS_TAC_PEN
        include_pen = self.mode in (EstimatorMode.VIS_PEN, EstimatorMode.VIS_TAC_PEN)

        if self._use_theseus and vision_valid:
            try:
                return self._solve_theseus(xi, zeta_t, pts, act, include_tac, include_pen)
            except Exception:
                # Theseus 失败则回退
                pass

        return self._solve_pytorch(
            xi, zeta_t, pts, act,
            include_vis=vision_valid or True,  # 无视觉时仍用弱先验
            include_tac=include_tac,
            include_pen=include_pen,
            weak_vis=not vision_valid,
        )

    def solve_batch(
        self,
        xi_init: np.ndarray,
        zeta: np.ndarray,
        contact_points: np.ndarray,
        activations: np.ndarray,
        vision_valid: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        批处理求解（B 帧并行）。

        Args:
            xi_init: (B, 4, 4)
            zeta: (B, 4, 4)
            contact_points: (B, K, 3)
            activations: (B, K)
            vision_valid: (B,) bool
        Returns:
            poses (B, 4, 4), costs (B,)
        """
        B = xi_init.shape[0]
        poses = []
        costs = []
        for i in range(B):
            vv = True if vision_valid is None else bool(vision_valid[i])
            r = self.solve(
                xi_init[i], zeta[i], contact_points[i], activations[i], vision_valid=vv,
            )
            poses.append(r.pose)
            costs.append(r.cost)
        return np.stack(poses, axis=0), np.asarray(costs, dtype=np.float64)

    # ------------------------------------------------------------------
    # Theseus 后端
    # ------------------------------------------------------------------
    def _solve_theseus(
        self,
        xi: torch.Tensor,
        zeta: torch.Tensor,
        pts: torch.Tensor,
        act: torch.Tensor,
        include_tac: bool,
        include_pen: bool,
    ) -> SolveResult:
        th = self._factory.th
        # 保证 pts/act 带 batch
        if pts.dim() == 2:
            pts = pts.unsqueeze(0)
        if act.dim() == 1:
            act = act.unsqueeze(0)

        objective, pose_var = self._factory.build_theseus_objective(
            xi_init=xi, zeta=zeta, contact_points=pts, activations=act,
            include_tac=include_tac, include_pen=include_pen,
        )
        optimizer = th.LevenbergMarquardt(
            objective,
            th.CholeskyDenseSolver,
            max_iterations=self.cfg.max_iterations,
            step_size=self.cfg.step_size,
            damping=self.cfg.damping,
        )
        layer = th.TheseusLayer(optimizer)
        layer.to(self.device)

        theseus_inputs = {
            "object_pose": self._factory._mat_to_theseus_se3(xi),
            "zeta_vis": self._factory._mat_to_theseus_se3(zeta),
            "tac_pts": pts,
            "tac_act": act,
            "pen_pts": pts,
        }
        # 仅传入 objective 中存在的 aux
        filtered = {k: v for k, v in theseus_inputs.items() if k in objective.aux_vars or k == "object_pose"}
        # Theseus 需要全部变量名；用更稳妥的 update
        try:
            out, info = layer.forward(
                theseus_inputs,
                optimizer_kwargs={"damping": self.cfg.damping, "verbose": False},
            )
        except TypeError:
            out, info = layer.forward(theseus_inputs)

        T = self._factory._theseus_se3_to_mat(pose_var).detach()
        self._last_pose = T
        cost = float(objective.error_squared_norm().mean().detach().cpu())
        iters = int(getattr(info, "last_iter", [self.cfg.max_iterations])[0]) if info else self.cfg.max_iterations
        return SolveResult(
            pose=T[0].cpu().numpy(),
            cost=cost,
            iterations=iters,
            backend="theseus",
            success=True,
        )

    # ------------------------------------------------------------------
    # 纯 PyTorch LM 回退
    # ------------------------------------------------------------------
    def _solve_pytorch(
        self,
        xi: torch.Tensor,
        zeta: torch.Tensor,
        pts: torch.Tensor,
        act: torch.Tensor,
        include_vis: bool,
        include_tac: bool,
        include_pen: bool,
        weak_vis: bool = False,
    ) -> SolveResult:
        """
        在 se(3) 切空间上做阻尼 Gauss-Newton / LM。
        状态用 twist δ 参数化：ξ ← ξ ⊞ δ。
        """
        xi = xi.clone().detach()
        if pts.dim() == 2:
            pts_b = pts.unsqueeze(0).expand(xi.shape[0], -1, -1)
        else:
            pts_b = pts
        if act.dim() == 1:
            act_b = act.unsqueeze(0).expand(xi.shape[0], -1)
        else:
            act_b = act

        damp = self.cfg.damping
        last_cost = float("inf")
        for it in range(self.cfg.max_iterations):
            xi = xi.detach().requires_grad_(True)
            residuals = []
            # 视觉
            if include_vis:
                r_vis = visual_residual(xi, zeta)  # (B, 6)
                w_vis = self.cfg.weight_vis * (0.05 if weak_vis else 1.0)
                e = (r_vis ** 2).sum(dim=-1, keepdim=True)
                rw = self.welsch.weight(e).sqrt()
                residuals.append(r_vis * rw * (w_vis ** 0.5))
            # 触觉
            if include_tac:
                r_tac = tactile_pull_residual(xi, pts_b, act_b, self.diff_sdf)
                e = r_tac ** 2
                rw = self.welsch.weight(e).sqrt()
                residuals.append(
                    (r_tac * rw * (self.cfg.weight_tac ** 0.5)).reshape(xi.shape[0], -1)
                )
            # 非穿透
            if include_pen:
                r_pen = penetration_residual(xi, pts_b, self.diff_sdf)
                residuals.append(
                    (r_pen * (self.cfg.weight_pen ** 0.5)).reshape(xi.shape[0], -1)
                )

            r = torch.cat(residuals, dim=-1)  # (B, M)
            cost = 0.5 * (r ** 2).sum(dim=-1)  # (B,)

            # 数值雅可比：对 twist 扰动（中心差分会慢，这里用 autograd 逐列）
            B, M = r.shape
            J = torch.zeros(B, M, 6, device=self.device, dtype=xi.dtype)
            for k in range(6):
                # 对当前 ξ 的左扰动
                basis = torch.zeros(B, 6, device=self.device, dtype=xi.dtype)
                basis[:, k] = 1.0
                eps = 1e-5
                xi_p = (se3_exp(basis * eps) @ xi).detach().requires_grad_(False)
                xi_m = (se3_exp(basis * (-eps)) @ xi).detach().requires_grad_(False)
                rp = self._pack_residuals(
                    xi_p, zeta, pts_b, act_b, include_vis, include_tac, include_pen, weak_vis,
                )
                rm = self._pack_residuals(
                    xi_m, zeta, pts_b, act_b, include_vis, include_tac, include_pen, weak_vis,
                )
                J[:, :, k] = (rp - rm) / (2.0 * eps)

            # LM: (J^T J + λ I) δ = -J^T r
            JT = J.transpose(-1, -2)
            H = JT @ J
            eye = torch.eye(6, device=self.device, dtype=xi.dtype).expand(B, 6, 6)
            H = H + damp * eye
            g = (JT @ r.unsqueeze(-1)).squeeze(-1)
            try:
                delta = -torch.linalg.solve(H, g.unsqueeze(-1)).squeeze(-1)
            except RuntimeError:
                delta = -torch.linalg.lstsq(H, g.unsqueeze(-1)).solution.squeeze(-1)

            xi_new = (se3_exp(delta * self.cfg.step_size) @ xi.detach())
            # 评估新代价
            with torch.no_grad():
                r_new = self._pack_residuals(
                    xi_new, zeta, pts_b, act_b, include_vis, include_tac, include_pen, weak_vis,
                )
                cost_new = 0.5 * (r_new ** 2).sum(dim=-1)
                # 简单 LM 阻尼调节
                improved = cost_new < cost.detach()
                damp = torch.where(
                    improved,
                    torch.full_like(cost_new, max(damp * 0.5, 1e-8)),
                    torch.full_like(cost_new, min(damp * 2.0, 1e3)),
                )
                # 仅接受改进的 batch 元素
                xi = torch.where(improved[:, None, None], xi_new, xi.detach())
                damp = float(damp.mean().item())
                cur = float(cost_new.mean().item())
                if abs(last_cost - cur) < self.cfg.tol:
                    last_cost = cur
                    break
                last_cost = cur

        self._last_pose = xi.detach()
        return SolveResult(
            pose=xi[0].detach().cpu().numpy(),
            cost=last_cost,
            iterations=it + 1,
            backend="pytorch_lm",
            success=True,
        )

    def _pack_residuals(
        self, xi, zeta, pts, act, include_vis, include_tac, include_pen, weak_vis,
    ) -> torch.Tensor:
        residuals = []
        if include_vis:
            r_vis = visual_residual(xi, zeta)
            w_vis = self.cfg.weight_vis * (0.05 if weak_vis else 1.0)
            e = (r_vis ** 2).sum(dim=-1, keepdim=True)
            rw = self.welsch.weight(e).sqrt()
            residuals.append(r_vis * rw * (w_vis ** 0.5))
        if include_tac:
            r_tac = tactile_pull_residual(xi, pts, act, self.diff_sdf)
            e = r_tac ** 2
            rw = self.welsch.weight(e).sqrt()
            residuals.append(
                (r_tac * rw * (self.cfg.weight_tac ** 0.5)).reshape(xi.shape[0], -1)
            )
        if include_pen:
            r_pen = penetration_residual(xi, pts, self.diff_sdf)
            residuals.append(
                (r_pen * (self.cfg.weight_pen ** 0.5)).reshape(xi.shape[0], -1)
            )
        return torch.cat(residuals, dim=-1)
