# Visuo-Tactile Panda — 手内视触觉 6D 位姿估计

基于 Mack et al. (ICRA 2025) 因子图方法的仿真与基准仓库，适配：

| 模块 | 选型 |
|------|------|
| 机械臂 | **官方** [franka_description](https://github.com/frankarobotics/franka_description)（FER/Panda + Franka Hand） |
| 触觉 | Paxini PX6AX GEN4（双指尖阵列） |
| 仿真 | **Isaac Sim（推荐）** / PyBullet（开发回退） |
| 优化 | Meta Theseus LM（含纯 PyTorch 回退） |

---

## 快速开始

```bash
cd visuo_tactile_panda
pip install -r requirements.txt
pip install xacro

# 1) 官方 Franka URDF + Paxini 指垫
python -m scripts.prepare_franka_assets --robot fer --ee franka_hand

# 2) 预计算 SDF
python -m scripts.generate_sdfs --resolution 64

# 3) Demo（无 Isaac 时自动回退 PyBullet，仍用官方 mesh URDF）
python -m scripts.run_demo --gui --steps 40 --backend pybullet
```

### 多方位接触建图（无 CAD，局部几何 + 实时位姿）

二值点阵 20×20、间距 1 mm、厚度 0；物体刚体位姿固定；多方位抓取 + FK 在基座系累积接触点，PCA 实时估计局部位姿。

**Isaac Sim（推荐）** — 视口内看臂运动 / 夹爪 / debug 点云 / 位姿轴：

```powershell
cd visuo_tactile_panda
powershell -ExecutionPolicy Bypass -File .\scripts\run_contact_mapping_isaac.ps1
# 或
E:\envs\env_isaacsim\python.exe -m scripts.run_contact_mapping_demo --backend isaac --gui
```

默认物体 `wire_clamp_1mm` 是吊弦装配场景（`3D models/接触线线夹组合（1mm间隙）`）：主片 + 副片为抓取目标，
接触线 / 12B 铜绞线 / 导流环 / 铜环线为静态障碍物（Z 朝上、圆环朝上，接触线沿基座 X）。
资产由 `python -m scripts.prepare_clamp_assets` 生成到 `assets/objects/dropper_1mm/`（SDF 网格缺失时自动重建）。
抓取由 `env/grasp_planner.py` 规划：按线夹侧面预测双垫接触、用 URDF 碰撞体避障、全位姿 IK、抓取间 RRT 转移；
不启 Isaac 的离线检查：`python -m scripts.check_scene_grasps`。可用 `--object-pos x y z`、`--object-yaw-deg` 调整摆放。

PyBullet 回退（仅基元物体）：

```powershell
python -m scripts.run_contact_mapping_demo --backend pybullet --gui
```

### Vitac GEN3 触觉建图联调

在 `visuo_tactile_panda` 目录运行。此模式使用同级 `Visuo` 的 Python 环境，依赖 NumPy 和 SciPy。

```powershell
..\Visuo\.venv\Scripts\python.exe -X utf8 -m scripts.run_contact_mapping_demo --backend kinematic
```

默认用 Franka URDF 运动学和圆柱几何模拟多方位接触。左右指垫暂对应 GEN3 模块 13、17。仿真用 20×20 虚拟触元和每侧 1.2 N 合成法向力，调用 Vitac 的 GEN3 滞回及去抖判定，再将判定为接触的指垫上的激活触元写入点云。输出 `outputs/vitac_gen3_contact_map.npy` 包含点云、局部位姿和逐帧 GEN3 判定及关节位置。

带 Matplotlib 和 Tk 的 Python 环境可加 `--gui` 显示点云和触觉图。铁路吊弦场景及完整物理仿真使用 Isaac Sim。

### Isaac Sim 5.1（推荐，pip 安装）

一键安装脚本默认将 Python 3.11 环境和 Isaac Sim 5.1 安装到 `E:\envs\env_isaacsim`。

```powershell
# 1) 安装（约数十 GB，需较长时间；需同意 NVIDIA Omniverse EULA）
powershell -ExecutionPolicy Bypass -File "D:\Mima\vitac\visuo_tactile_panda\scripts\install_isaacsim.ps1"

# 2) 进入项目目录并检查
Set-Location "D:\Mima\vitac\visuo_tactile_panda"
E:\envs\env_isaacsim\python.exe -m scripts.check_isaac_env

# 3) 冒烟（加载官方 Franka + 抓取步进）
.\scripts\run_smoke_isaac.bat

# 4) 运行 demo（含 GUI）
powershell -ExecutionPolicy Bypass -File .\scripts\run_isaac_demo.ps1
```

或手动：

```powershell
cd visuo_tactile_panda
conda activate E:\envs\env_isaacsim
$env:OMNI_KIT_ACCEPT_EULA = "YES"
python -m scripts.prepare_franka_assets
python -m scripts.smoke_isaac --gui --steps 15
python -m scripts.run_demo --backend isaac --gui --steps 40
```

说明：本机驱动 621 需走 **D3D12**（`isaac_bootstrap` 已默认 `--/app/vulkan=false`）。

---

## 仓库结构

```text
visuo_tactile_panda/
├── assets/franka_panda/
│   ├── official_franka_description/   # 官网模型仓库
│   ├── generated/                     # 展开 URDF / USD 缓存
│   └── panda_with_paxini.urdf         # 简化回退（不推荐）
├── env/
│   ├── base_env.py                    # 统一接口 + create_panda_env()
│   ├── isaac_env.py                   # Isaac Sim 后端
│   ├── panda_env.py                   # PyBullet 后端（官方 URDF）
│   └── tactile_sensor.py
├── estimator/  sensors/  benchmarks/  scripts/  configs/
└── tests/
```

---

## 因子图（与论文对齐）

\[
\xi^* = \arg\min_{\xi}\ \frac{1}{2}\sum_j \rho\!\left(w_j\|r_j(\xi,z_j)\|_{\Sigma_j}^2\right)
\]

| 因子 | 残差 |
|------|------|
| 视觉 \(f_{vis}\) | \(r_{vis}=\log(\xi^{-1}\zeta)^\vee\in\mathbb{R}^6\) |
| 触觉 \(f_{tac}\) | \(r_{tac,k}=y_k\cdot\max(0,\phi_{sdf}(\xi^{-1}p_{c,k}))\) |
| 非穿透 \(f_{pen}\) | \(r_{pen,k}=\min(0,\phi_{sdf}(\xi^{-1}p_{c,k}))\) |

消融模式：`vis` / `vis_pen` / `vis_tac_pen`。

---

## 基准协议

1. 抓取 YCB 物体并抬升  
2. 腕关节旋转诱导遮挡  
3. 视觉遮挡 > 60% 丢弃  
4. 指标：ADD-S；对比 `vis` / `vis_pen` / `vis_tac_pen`

```bash
python -m scripts.run_benchmark --objects 005_tomato_soup_can --steps 60 --backend pybullet
```

---

## 引用

```
Mack et al., "Visuo-Tactile Object Pose Estimation for a Multi-Finger
Robot Hand with Low-Resolution In-Hand Tactile Sensing", ICRA 2025.
```

## License

MIT（官方 Franka 模型遵循其仓库 Apache-2.0）
