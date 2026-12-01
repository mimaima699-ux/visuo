# 学生分发包说明 — 传感器物理接口与实机验证

本包是 **Visuo-Tactile Panda** 课程/课题用快照，用于：

1. 在仿真里复现双指 Paxini 触觉建图流程；  
2. **把真实 Paxini PX6AX GEN4 传感器接到同一数据接口**；  
3. 在实机（Franka + 双指垫）上做接触读数与建图验证。

---

## 1. 包内容（已剔除）

| 包含 | 不含（减小体积 / 避免本机路径） |
|------|----------------------------------|
| 源码 `env/` `sensors/` `estimator/` `viz/` `scripts/` `tests/` | `.git/`、`outputs/`、`__pycache__/` |
| Franka 官方描述 + 已生成 URDF | Isaac Sim 安装本体（需自装） |
| 吊弦场景资产 `assets/objects/dropper_1mm/`（含 ply；SDF 可重建） | 本机绝对路径缓存、临时视频 |
| `3D models/` 源模型（glb） | `*.elf` 等无关二进制 |

解压后目录名应为 `visuo_tactile_panda/`。

---

## 2. 环境（两档）

### A. 仅仿真 / 接口联调（轻量）

```powershell
cd visuo_tactile_panda
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.prepare_franka_assets --robot fer --ee franka_hand
python -m pytest -q tests
python -m scripts.smoke_paxini_hw --dry-run
```

### B. Isaac 仿真演示（可选，体积大）

按 `README.md` 将 Isaac Sim 5.1 安装到默认目录 `E:\envs\env_isaacsim`，然后运行建图脚本。

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_contact_mapping_isaac.ps1
```

若缺少 `assets/objects/dropper_1mm/*.npy`，首次运行会自动用 `prepare_clamp_assets` / `load_scene_asset` 重建（约 1 分钟）。

---

## 3. 传感器物理接口（作业核心）

仿真与实机共用结构体 **`PaxiniReading`**（`env/tactile_sensor.py`）：

| 字段 | 含义 |
|------|------|
| `activations` | `(K,)`，K=400（20×20），∈[0,1] 或二值 |
| `forces` | `(K,)`，法向力估计（无标定时可先等于 activations） |
| `contact_mask` | `(K,)` bool |
| `contact_points_world` | `(K,3)` 触元世界坐标（实机用 FK 垫位姿变换） |
| `pad_name` | `"left"` / `"right"` |

**请只改这一处驱动骨架：**

```text
sensors/paxini_hw.py
```

需要实现三个方法：

1. `_open_device()` — 打开串口 / USB / 厂商 SDK  
2. `_read_raw_frames()` — 返回 `{"left": ndarray, "right": ndarray}`  
3. `_close_device(handle)` — 关闭设备  

可选：改 `PaxiniHwConfig` 里的 `transpose` / `flip_u` / `flip_v`，对齐固件行列与仿真触元顺序。

联调：

```powershell
python -m scripts.smoke_paxini_hw --port COM3 --frames 30 --save outputs/hw_frame.npz
```

未实现驱动时，`--dry-run` 应打印 `OK`；连真机前务必确认左右垫、行列方向与夹爪内侧一致。

---

## 4. 实机验证建议步骤

1. **离线仿真对照**：跑通 `run_contact_mapping_demo`（Isaac 或仅看几何触觉），记下某次抓取的左右激活图形状。  
2. **单垫静态压测**：手指压在已知形状（圆柱/平面）上，用 `smoke_paxini_hw` 看激活条带是否合理。  
3. **双垫对侧一致性**：左右同时接触时，mask 应对称或符合物体截面。  
4. **挂到机器人**：用实机 FK 得到 `pad_poses`，调用 `drv.read(pad_poses=...)`，把返回的 `PaxiniReading` 喂给现有 `ContactGeometryMap.integrate`（与 demo 中 `sense()` 相同）。  
5. **安全**：实机闭合请限力矩 / 限开口；障碍物场景（吊弦）务必先在仿真里确认无碰撞路径。

仿真里几何触觉入口是 `env.read_tactile_geometric(...)`；实机应改为硬件 `read()`，**不要**再查物体 SDF。

---

## 5. 坐标与垫约定（必读）

- TCP：法兰 → 绕 z −45° → 沿 z 0.1034 m；双垫中点 ≈ TCP。  
- 垫局部系：`x` 宽、`y` 法向（左 −y 朝内）、`z` 沿指尖。  
- Demo 覆盖为 20×20 mm、间距 1 mm、厚度 0；URDF 可视化垫仍可能是 22×36×4 mm，以配置为准。  
- 吊弦场景物体系：Z 朝上（圆环朝上），Y = 夹持闭合轴，X = 接触线方向。

---

## 6. 常见问题

| 现象 | 排查 |
|------|------|
| `NotImplementedError` | 尚未填写 `paxini_hw.py` 三个方法 |
| 激活位置左右反了 | 交换 left/right，或设 `flip_u` |
| 条带方向转 90° | `transpose=True` |
| Isaac 找不到 URDF | 先 `prepare_franka_assets`；或按 README 同步到无空格路径 `C:/vt_assets/...` |
| dropper SDF 缺失 | `python -m scripts.prepare_clamp_assets` |

---

## 7. 提交建议（给助教）

请提交：

- 修改后的 `sensors/paxini_hw.py`（及厂商 SDK 依赖说明）  
- `python -m scripts.smoke_paxini_hw --port ... --save hw_frame.npz` 得到的一帧  
- 一段实机短视频或激活热图（左右垫）  
- 简短说明：通信方式、行列约定、阈值标定方法  

不要提交 Isaac 环境、`.venv`、大视频原片（可用压缩预览）。
