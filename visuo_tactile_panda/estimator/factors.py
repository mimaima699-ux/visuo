"""
Theseus 自定义代价函数：视觉位姿、触觉接触、非穿透先验。

数学形式对齐 Mack et al., ICRA 2025：
  r_vis = log(ξ^{-1} ζ)^∨ ∈ R^6
  r_tac,k = y_k · max(0, φ_sdf(ξ^{-1} p_{c,k}))
  r_pen,k = min(0, φ_sdf(ξ^{-1} p_{c,k}))
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .sdf_utils import DifferentiableSDF, invert_se3


# ----------------------------------------------------------------------
# SE(3) / so(3) 工具（纯 PyTorch，不依赖 Theseus 内部实现细节）
# ----------------------------------------------------------------------
def skew(v: torch.Tensor) -> torch.Tensor:
    """(…, 3) → (…, 3, 3) 反对称矩阵。"""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    O = torch.zeros_like(x)
    return torch.stack(
        [
            torch.stack([O, -z, y], dim=-1),
            torch.stack([z, O, -x], dim=-1),
            torch.stack([-y, x, O], dim=-1),
        ],
        dim=-2,
    )


def so3_log(R: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    SO(3) 对数映射 → so(3) 向量 (…, 3)。
    使用标准公式：θ = acos((tr(R)-1)/2), ω = θ/(2sinθ) vee(R-R^T)
    """
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = torch.clamp(0.5 * (tr - 1.0), -1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_theta)
    # vee(R - R^T)
    vee = torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    sin_theta = torch.sin(theta)
    # 小角度：ω ≈ 0.5 * vee
    small = theta < eps
    scale = torch.where(
        small,
        0.5 * torch.ones_like(theta),
        theta / (2.0 * sin_theta.clamp_min(eps)),
    )
    return vee * scale.unsqueeze(-1)


def se3_log(T: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    SE(3) 对数映射 → twist (…, 6) = [ρ, ω]。
    采用常见近似：ω = log(R), ρ = V^{-1} t
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3]
    w = so3_log(R, eps=eps)
    theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp_min(eps)
    # V^{-1} = I - 0.5[ω]× + (1/θ² - (1+cosθ)/(2θsinθ)) [ω]×²
    K = skew(w)
    K2 = K @ K
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    a = (1.0 / (theta * theta) - (1.0 + cos_t) / (2.0 * theta * sin_t)).unsqueeze(-1)
    eye = torch.eye(3, device=T.device, dtype=T.dtype).expand(K.shape)
    Vinv = eye - 0.5 * K + a * K2
    # 小角度回退
    small = (theta.squeeze(-1) < eps)
    rho = (Vinv @ t.unsqueeze(-1)).squeeze(-1)
    rho = torch.where(small.unsqueeze(-1), t, rho)
    return torch.cat([rho, w], dim=-1)


def se3_exp(twist: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """twist (…, 6)=[ρ,ω] → SE(3) (…, 4, 4)。"""
    rho = twist[..., :3]
    w = twist[..., 3:]
    theta = torch.linalg.norm(w, dim=-1, keepdim=True).clamp_min(eps)
    K = skew(w)
    K2 = K @ K
    eye = torch.eye(3, device=twist.device, dtype=twist.dtype).expand(K.shape)
    # Rodrigues
    A = torch.sin(theta) / theta
    B = (1.0 - torch.cos(theta)) / (theta * theta)
    R = eye + A.unsqueeze(-1) * K + B.unsqueeze(-1) * K2
    # V
    C = (theta - torch.sin(theta)) / (theta * theta * theta)
    V = eye + B.unsqueeze(-1) * K + C.unsqueeze(-1) * K2
    t = (V @ rho.unsqueeze(-1)).squeeze(-1)
    # 小角度
    small = (theta.squeeze(-1) < eps)
    R = torch.where(small[..., None, None], eye + K, R)
    t = torch.where(small.unsqueeze(-1), rho, t)
    T = torch.zeros(*twist.shape[:-1], 4, 4, device=twist.device, dtype=twist.dtype)
    T[..., :3, :3] = R
    T[..., :3, 3] = t
    T[..., 3, 3] = 1.0
    return T


def pose_error_se3(xi: torch.Tensor, zeta: torch.Tensor) -> torch.Tensor:
    """r_vis = log(ξ^{-1} ζ)^∨ ，形状 (B, 6)。"""
    return se3_log(invert_se3(xi) @ zeta)


# ----------------------------------------------------------------------
# Welsch 鲁棒损失
# ----------------------------------------------------------------------
class WelschLoss(torch.nn.Module):
    """
    Welsch / Leclerc 鲁棒损失：ρ(e) = 1 - exp(-e / (2 c²))
    其中 e = ||r||_Σ² （已加权的残差平方和）。
    """

    def __init__(self, c: float = 1.0) -> None:
        super().__init__()
        self.c = float(c)

    def forward(self, residual_sq: torch.Tensor) -> torch.Tensor:
        """residual_sq: 任意形状的平方残差。"""
        c2 = self.c * self.c
        return 1.0 - torch.exp(-residual_sq / (2.0 * c2))

    def weight(self, residual_sq: torch.Tensor) -> torch.Tensor:
        """IRLS 权重：ρ'(e)，用于加权最小二乘。"""
        c2 = self.c * self.c
        return torch.exp(-residual_sq / (2.0 * c2)) / (2.0 * c2)


# ----------------------------------------------------------------------
# 残差计算（可在无 Theseus 时单独使用 / 单元测试）
# ----------------------------------------------------------------------
def visual_residual(
    xi: torch.Tensor,
    zeta: torch.Tensor,
) -> torch.Tensor:
    """视觉位姿残差 (B, 6)。"""
    return pose_error_se3(xi, zeta)


def tactile_pull_residual(
    xi: torch.Tensor,
    contact_points_world: torch.Tensor,
    activations: torch.Tensor,
    sdf: DifferentiableSDF,
) -> torch.Tensor:
    """
    触觉接触“拉近”残差。

    Args:
        xi: (B, 4, 4) 物体世界系位姿
        contact_points_world: (B, K, 3) 或 (K, 3)
        activations: (B, K) 或 (K,)
        sdf: 可微 SDF
    Returns:
        (B, K) 残差：y_k * max(0, φ(ξ^{-1} p_k))
    """
    if contact_points_world.dim() == 2:
        contact_points_world = contact_points_world.unsqueeze(0).expand(xi.shape[0], -1, -1)
    if activations.dim() == 1:
        activations = activations.unsqueeze(0).expand(xi.shape[0], -1)

    xi_inv = invert_se3(xi)  # (B, 4, 4)
    # 点变换到物体系
    B, K, _ = contact_points_world.shape
    pts = contact_points_world
    R = xi_inv[:, None, :3, :3]  # (B, 1, 3, 3)
    t = xi_inv[:, None, :3, 3]   # (B, 1, 3)
    pts_obj = (R @ pts.unsqueeze(-1)).squeeze(-1) + t  # (B, K, 3)
    phi = sdf(pts_obj)  # (B, K)
    return activations * F.relu(phi)


def penetration_residual(
    xi: torch.Tensor,
    contact_points_world: torch.Tensor,
    sdf: DifferentiableSDF,
) -> torch.Tensor:
    """
    非穿透残差：min(0, φ) = -relu(-φ)

    对所有触元（不论是否激活）施加，防止物体穿入指垫。
    Returns:
        (B, K)
    """
    if contact_points_world.dim() == 2:
        contact_points_world = contact_points_world.unsqueeze(0).expand(xi.shape[0], -1, -1)

    xi_inv = invert_se3(xi)
    pts = contact_points_world
    R = xi_inv[:, None, :3, :3]
    t = xi_inv[:, None, :3, 3]
    pts_obj = (R @ pts.unsqueeze(-1)).squeeze(-1) + t
    phi = sdf(pts_obj)
    return torch.minimum(phi, torch.zeros_like(phi))


# ----------------------------------------------------------------------
# Theseus CostFunction 包装（若 theseus 可用）
# ----------------------------------------------------------------------
def try_import_theseus():
    try:
        import theseus as th
        return th
    except ImportError:
        return None


class TheseusFactorFactory:
    """
    构建 Theseus 因子的工厂。

    若 Theseus 未安装，仍可通过 `*ResidualModule` 做纯 PyTorch LM。
    """

    def __init__(
        self,
        sdf: DifferentiableSDF,
        welsch_c: float = 1.0,
        weight_vis: float = 1.0,
        weight_tac: float = 10.0,
        weight_pen: float = 50.0,
    ) -> None:
        self.sdf = sdf
        self.welsch = WelschLoss(c=welsch_c)
        self.weight_vis = weight_vis
        self.weight_tac = weight_tac
        self.weight_pen = weight_pen
        self.th = try_import_theseus()

    def build_theseus_objective(
        self,
        xi_init: torch.Tensor,
        zeta: torch.Tensor,
        contact_points: torch.Tensor,
        activations: torch.Tensor,
        include_tac: bool = True,
        include_pen: bool = True,
    ):
        """
        构建 Theseus Objective。

        变量：pose (SE3)
        因子：vis / tac / pen
        """
        th = self.th
        if th is None:
            raise ImportError("未安装 theseus-ai，请 pip install theseus-ai")

        # Theseus SE3 变量（内部用四元数+平移）
        pose = th.SE3(name="object_pose", tensor=self._mat_to_theseus_se3(xi_init))
        objective = th.Objective()

        # ---- 视觉因子 ----
        zeta_aux = th.SE3(name="zeta_vis", tensor=self._mat_to_theseus_se3(zeta))
        # 使用 AutodiffCostFunction 包装残差
        def vis_err(optim_vars, aux_vars):
            T = self._theseus_se3_to_mat(optim_vars[0])
            Z = self._theseus_se3_to_mat(aux_vars[0])
            r = visual_residual(T, Z)  # (B, 6)
            # Welsch 作用在残差范数上：返回加权残差
            e = (r ** 2).sum(dim=-1, keepdim=True)
            w = self.welsch.weight(e).sqrt()
            return r * w * (self.weight_vis ** 0.5)

        vis_cost = th.AutodiffCostFunction(
            [pose], vis_err, 6, aux_vars=[zeta_aux], name="f_vis",
        )
        objective.add(vis_cost)

        # ---- 触觉因子 ----
        if include_tac:
            pts_aux = th.Variable(contact_points, name="tac_pts")
            act_aux = th.Variable(activations, name="tac_act")

            def tac_err(optim_vars, aux_vars):
                T = self._theseus_se3_to_mat(optim_vars[0])
                pts = aux_vars[0].tensor
                act = aux_vars[1].tensor
                r = tactile_pull_residual(T, pts, act, self.sdf)  # (B, K)
                e = r ** 2
                w = self.welsch.weight(e).sqrt()
                return (r * w * (self.weight_tac ** 0.5)).reshape(T.shape[0], -1)

            K = contact_points.shape[-2]
            tac_cost = th.AutodiffCostFunction(
                [pose], tac_err, K, aux_vars=[pts_aux, act_aux], name="f_tac",
            )
            objective.add(tac_cost)

        # ---- 非穿透因子 ----
        if include_pen:
            pts_pen = th.Variable(contact_points, name="pen_pts")

            def pen_err(optim_vars, aux_vars):
                T = self._theseus_se3_to_mat(optim_vars[0])
                pts = aux_vars[0].tensor
                r = penetration_residual(T, pts, self.sdf)
                # 穿透惩罚通常不加 Welsch（始终硬约束倾向）
                return (r * (self.weight_pen ** 0.5)).reshape(T.shape[0], -1)

            K = contact_points.shape[-2]
            pen_cost = th.AutodiffCostFunction(
                [pose], pen_err, K, aux_vars=[pts_pen], name="f_pen",
            )
            objective.add(pen_cost)

        return objective, pose

    @staticmethod
    def _mat_to_theseus_se3(T: torch.Tensor) -> torch.Tensor:
        """
        (B, 4, 4) → Theseus SE3 张量 (B, 7) = [x,y,z, qw,qx,qy,qz]
        Theseus 默认四元数顺序为 (w, x, y, z)。
        """
        if T.dim() == 2:
            T = T.unsqueeze(0)
        R = T[:, :3, :3]
        t = T[:, :3, 3]
        # 矩阵 → 四元数 (w,x,y,z)
        q = _rotmat_to_quat_wxyz(R)
        return torch.cat([t, q], dim=-1)

    @staticmethod
    def _theseus_se3_to_mat(se3_var) -> torch.Tensor:
        """Theseus SE3 → (B, 4, 4)。"""
        # theseus SE3 有 .tensor 或 .to_matrix()
        if hasattr(se3_var, "to_matrix"):
            return se3_var.to_matrix()
        ten = se3_var.tensor  # (B, 7)
        t = ten[:, :3]
        q = ten[:, 3:]  # wxyz
        R = _quat_wxyz_to_rotmat(q)
        T = torch.zeros(ten.shape[0], 4, 4, device=ten.device, dtype=ten.dtype)
        T[:, :3, :3] = R
        T[:, :3, 3] = t
        T[:, 3, 3] = 1.0
        return T


def _rotmat_to_quat_wxyz(R: torch.Tensor) -> torch.Tensor:
    """(B, 3, 3) → (B, 4) wxyz。"""
    B = R.shape[0]
    q = torch.zeros(B, 4, device=R.device, dtype=R.dtype)
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    for i in range(B):
        m = R[i]
        t = trace[i]
        if t > 0:
            s = torch.sqrt(t + 1.0) * 2
            q[i, 0] = 0.25 * s
            q[i, 1] = (m[2, 1] - m[1, 2]) / s
            q[i, 2] = (m[0, 2] - m[2, 0]) / s
            q[i, 3] = (m[1, 0] - m[0, 1]) / s
        else:
            # 简化：对角最大元分支
            if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
                s = torch.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
                q[i, 0] = (m[2, 1] - m[1, 2]) / s
                q[i, 1] = 0.25 * s
                q[i, 2] = (m[0, 1] + m[1, 0]) / s
                q[i, 3] = (m[0, 2] + m[2, 0]) / s
            elif m[1, 1] > m[2, 2]:
                s = torch.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
                q[i, 0] = (m[0, 2] - m[2, 0]) / s
                q[i, 1] = (m[0, 1] + m[1, 0]) / s
                q[i, 2] = 0.25 * s
                q[i, 3] = (m[1, 2] + m[2, 1]) / s
            else:
                s = torch.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
                q[i, 0] = (m[1, 0] - m[0, 1]) / s
                q[i, 1] = (m[0, 2] + m[2, 0]) / s
                q[i, 2] = (m[1, 2] + m[2, 1]) / s
                q[i, 3] = 0.25 * s
    return q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-12)


def _quat_wxyz_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """(B, 4) wxyz → (B, 3, 3)。"""
    q = q / (torch.linalg.norm(q, dim=-1, keepdim=True) + 1e-12)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    B = q.shape[0]
    R = torch.zeros(B, 3, 3, device=q.device, dtype=q.dtype)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R
