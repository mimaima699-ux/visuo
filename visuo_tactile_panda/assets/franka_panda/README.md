# Franka 官方模型 + Paxini PX6AX

## 目录

| 路径 | 说明 |
|------|------|
| `official_franka_description/` | [frankarobotics/franka_description](https://github.com/frankarobotics/franka_description) 官方仓库（含 FER/FR3 mesh） |
| `generated/fer_franka_hand_with_paxini.urdf` | 展开后的仿真 URDF（绝对 mesh 路径 + Paxini 指垫） |
| `generated/*.usd` | Isaac Sim 导入缓存（首次运行自动生成） |
| `panda_with_paxini.urdf` | **仅作回退**的简化几何，不建议用于正式实验 |

## 准备资产

```bash
# 若尚未克隆官方仓库
git clone --depth 1 https://github.com/frankarobotics/franka_description.git ^
  assets/franka_panda/official_franka_description

pip install xacro
python -m scripts.prepare_franka_assets --robot fer --ee franka_hand
```

- `fer` = 原 Franka Emika Robot / Panda（官网仍提供，但标记为 legacy）
- 若硬件是 FR3：`--robot fr3`

## Isaac Sim

1. 安装 [NVIDIA Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/) ≥ 4.2  
2. 用 **Isaac 自带 Python** 启动（普通 conda 环境通常没有 `isaacsim` 模块）:

```bat
:: 示例路径，按本机安装修改
"C:\IsaacSim\python.bat" -m scripts.run_demo --backend isaac --gui --steps 40
```

首次运行会把官方 URDF 转为 `generated/*.usd`。也可在 Isaac GUI 中：  
`File > Import` → 选择 `generated/fer_franka_hand_with_paxini.urdf` → 保存 USD。

## PyBullet（开发用）

未装 Isaac 时，demo 会自动回退 PyBullet，但仍优先加载**同一份官方 URDF**：

```bash
python -m scripts.run_demo --backend pybullet --gui
```

## Paxini 指垫

挂在 `fer_leftfinger` / `fer_rightfinger` 内侧：

- link: `paxini_left_pad`, `paxini_right_pad`
- 尺寸: 22 × 4 × 36 mm
