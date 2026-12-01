# Visuo：视触融合物体位姿估计（Mack 等，ICRA 2025）

本项目复现论文 *Visuo-Tactile Object Pose Estimation for a Multi-Finger Robot Hand with Low-Resolution In-Hand Tactile Sensing* 的**几何建模与优化阶段**。输入为视觉估计的物体 6D 位姿、触觉二值接触、关节角、包含触觉垫几何信息的机械手 URDF，以及封闭的物体网格；输出为融合后的物体 6D 位姿。

论文使用 [FoundationPose](https://github.com/NVlabs/FoundationPose) 生成视觉位姿。当前工作站的视觉环境位于 WSL2 发行版 `Visuo-FoundationPose`，使用 Python 3.12、PyTorch 2.7.1 和 CUDA 12.8。运行融合前，将 FoundationPose 的 4×4 位姿矩阵转换到 URDF 基座坐标系，再写入融合输入 JSON。几何与因子图阶段可在 Windows Python 环境中独立运行。

## 在当前工作站运行 FoundationPose

在 PowerShell 中检查已安装的 CUDA 扩展、模型权重和官方 `mustard0` 示例，再启动离线推理。每次运行创建独立的输出目录。

```powershell
$scene = '/mnt/d/Mima/vitac/Visuo/FoundationPose'
$dest = "$scene/debug/mustard0-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
wsl.exe -d Visuo-FoundationPose -u root --cd $scene -- /opt/foundationpose/bin/python -B check_env.py --demo-data
wsl.exe -d Visuo-FoundationPose -u root --cd $scene -- env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 /opt/foundationpose/bin/python -B run_demo.py --debug 0 --debug_dir $dest
```

每帧的 4×4 相机系位姿写入该输出目录下的 `ob_in_cam`。PaXini PX-6AX-GEN3 继续用 Windows 环境读取串口，见下方 GEN3 触觉设备章节。

## Windows PowerShell 安装与测试

在 VS Code 中打开 `D:\Mima\vitac\Visuo`，新建 PowerShell 终端，执行：

```powershell
cd D:\Mima\vitac\Visuo
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,serial]"
.\.venv\Scripts\python.exe -m pytest tests --ignore=tests/_pytest_tmp -q
```

核心依赖是 NumPy、SciPy、Trimesh 和 Rtree；串口功能还需要 pyserial。独立运行融合阶段不需要 PyTorch、Theseus 或 MuJoCo。本项目使用 NumPy/SciPy 实现论文中的数学残差，并以类似 Levenberg–Marquardt（LM）的方法求解；它并非作者 Theseus 代码的移植。

## 运行合成示例

```powershell
.\.venv\Scripts\python.exe examples\make_toy_data.py
.\.venv\Scripts\python.exe -m visuo.cli build-sdf --mesh examples\generated\object_box.stl --output examples\generated\object_box_sdf.npz --resolution 64
.\.venv\Scripts\python.exe -m visuo.cli fuse --sdf examples\generated\object_box_sdf.npz --hand examples\generated\hand.json --frame examples\generated\frame.json --output examples\generated\result.json
```

结果保存在 `examples/generated/result.json`。此示例使用合成方盒和三个固定触觉垫，只验证代码流程，**不是**论文中的 YCB 实验。为了缩短运行时间，这里使用 64 的 SDF 分辨率；默认 `--resolution 128` 更接近论文设置。

连续跟踪时，将多个与 `frame.json` 格式相同的对象放进一个 JSON 列表，再执行 `visuo track --frames frames.json`，同时传入与 `fuse` 相同的 `--sdf`、`--hand`、`--setting` 和可选的 `--output` 参数。每帧的融合结果会自动作为下一帧的初值。

## 融合输入格式

`hand.json` 描述机械手 URDF 和触觉垫：

```json
{
  "urdf": "path/to/hand.urdf",
  "base_link": "base",
  "pads": [
    {"link": "finger_link", "width": 0.02, "length": 0.03,
     "xyz": [0, 0, 0], "rpy": [0, 0, 0],
     "spacing": 0.001, "corner_radius": 0.002}
  ]
}
```

`width` 和 `length` 是矩形有效表面的宽、长，单位为米。触觉垫局部表面位于 Z=0 的 XY 平面。`xyz` 和 `rpy` 指定连杆坐标系中的“连杆到触觉垫”变换，也可使用 4×4 矩阵 `link_from_pad`。`pads` 顺序必须与 `contacts` 顺序一致。论文中的机械手有 16 个触觉垫；代码允许任意正数个触觉垫，以支持其他机械手和合成测试。

`frame.json` 描述一个时刻：

```json
{
  "visual_pose_base_object": [[1, 0, 0, 0], [0, 1, 0, 0],
                              [0, 0, 1, 0], [0, 0, 0, 1]],
  "joint_positions": {"finger_joint": 0.2},
  "contacts": [1],
  "initial_pose_base_object": [[1, 0, 0, 0], [0, 1, 0, 0],
                                [0, 0, 1, 0], [0, 0, 0, 1]]
}
```

`initial_pose_base_object` 可省略。处理序列时，可按论文做法将前一帧融合位姿作为下一帧初值。`visual_pose_base_object`、URDF 正向运动学生成的所有触觉垫点，以及可选初值，**必须使用同一个 URDF 基座坐标系**。若 FoundationPose 输出相机到物体的位姿 `T_camera_object`，应传入 `T_base_camera @ T_camera_object`。距离单位均为米；关节角和 RPY 角单位均为弧度。

FoundationPose 的 `run_demo.py` 将位姿保存为纯文本 4×4 矩阵。独立标定 `T_base_camera` 并将其保存为另一个纯文本 4×4 矩阵后，可以执行：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli import-foundationpose --pose path\to\pose.txt --base-from-camera path\to\T_base_camera.txt --template path\to\frame_with_contacts.json --output path\to\frame_for_fusion.json
```

模板 JSON 提供 `joint_positions` 和 `contacts`；命令会替换其中的视觉位姿。该命令只读取 FoundationPose 的输出，**不会运行 FoundationPose**。

若要用于真实 ISyHand，需要取得 v2 版 URDF、准确的触觉垫尺寸与变换、相机到基座的外参、原始传感器接触阈值、物体网格和逐帧关节读数。[ISyHand 官网](https://isyhand.is.mpg.de/) 表示注册后可下载 v2 URDF。公开的 v6 硬件文件与论文所用 v2 机械手不同。

## 算法与论文的对应关系

设候选物体位姿为 `T`、视觉位姿为 `Z`、第 `k` 个触觉垫的二值接触为 `y_k`、该触觉垫在基座坐标系下的表面采样点为 `p_k,i`：

1. 视觉残差为六维 SE(3) 旋量坐标 `Log(T^-1 Z)`。
2. 对每个触觉垫，选择 `p_c,k = argmin_i SDF(T^-1 p_k,i)`。物体网格外的 SDF 为正，内部为负。
3. 触觉残差为 `y_k max(0, SDF(T^-1 p_c,k))`。报告接触时，它惩罚触觉垫与物体之间的间隙。
4. 非穿透残差为 `min(0, SDF(T^-1 p_c,k))`，不论是否报告接触都会惩罚穿入物体。
5. 最小化加权代价；对视觉因子和有效触觉因子使用 Welsch 鲁棒损失。本实现中的非穿透惩罚保持二次形式。

触觉垫默认按 1 mm 间距采样，并剔除半径 2 mm 的圆角区域。物体 SDF 默认使用 128×128×128 网格和三线性插值。查询点超出网格时，使用最近边界值加上该点到网格盒的距离，近似处理方式与论文一致。首帧默认由视觉位姿初始化，后续帧可由前一帧融合位姿初始化。`--setting simulation` 将 LM 迭代上限设为 5 次，`--setting real` 设为 2 次，两者的阻尼均为 0.02。

## 复现范围与评估

论文没有公开全部因子权重、真实传感器接触阈值、v2 触觉垫的精确标定、全部坐标变换或完整代码与数据。因此，本项目提供的是**算法层面的复现**，不能据此声称复现论文的 ADD-S 数值或 13.3 Hz 运行速度。本地 SDF 生成和数值雅可比计算可能比论文的 CUDA/Theseus 实现慢。真实系统还需要验证相机与机械手标定及时间同步。

三个因子权重默认均为 `1.0`，这是因论文未公布数值而采用的实现假设。`fuse` 和 `track` 均支持 `--weight-visual`、`--weight-tactile`、`--weight-penetration`。这些参数缩放平方残差，因此单位或平移与旋转的相对缩放改变时，实际权重也会改变。视觉因子直接使用六个旋量分量；比较物理精度前需做针对具体应用的标定。

如果有真实 4×4 位姿，可使用下列命令计算 ADD-S，结果以米和厘米报告：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli evaluate --mesh object.stl --estimated estimated_pose.txt --ground-truth true_pose.txt
```

实现计算的是估计位姿下网格顶点到真实位姿下网格**表面**的距离，符合论文的定义。两个位姿必须处于同一坐标系，且使用同一物体网格坐标。

## GEN3 触觉设备：读取、采集与转换

目前连接的 GEN3 高速通信板位于 `COM5`，固件为 `ADAPTER_FW02.32`，活动模块编号为 13 和 17，每个模块有 135 个测点。读取一次合力和可选的逐测点三轴力：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-read --port COM5 --distributed --output examples\generated\gen3_distributed_snapshot.json
```

该读取程序只发送寄存器读取请求。此前的按压／松开检查中，13 号模块的合力 Fy 从约 0 N 变化到 -1.5～-2.2 N，松开后恢复；17 号模块的 Fy 变化较小。那次检查的合力 Fz 始终为 0 N，逐测点 Fz 之和也未出现清晰的接触峰值。项目中的接触标定 JSON 只是软件示例，**不是硬件标定结果**。将任意力分量转换为用于融合的二值接触前，应反复按压传感器正面，确认安装方向和法向轴。顶层 `normal_force_n` 字段以及 `paxini-contacts` 命令目前仅使用合力 Fz。


### 在 VS Code 中先采集，再转换

先确认 `COM5` 没有被其他程序占用，并在项目目录打开 PowerShell。**采集命令成功结束后**才会得到供转换读取的 JSONL 文件：

```powershell
cd D:\Mima\vitac\Visuo
New-Item -ItemType Directory -Force examples\generated
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-record --port COM5 --duration 40 --output examples\generated\my_capture_03.jsonl
Test-Path examples\generated\my_capture_03.jsonl
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-contact-recording --input examples\generated\my_capture_03.jsonl --output examples\generated\my_contacts_03.json
```

`Test-Path` 应输出 `True`，然后再运行转换命令。若采集命令报错、被 `Ctrl+C` 中断，或没有打印 `Saved ... GEN3 samples`，请先检查采集是否成功，**不要直接运行转换**。`FileNotFoundError: ... my_capture_01.jsonl` 表示转换时找不到该输入文件；不会自动执行采集。命令中的文件名末尾不要追加反斜杠 `\`，例如应写 `my_capture_03.jsonl`，而不是 `my_capture_03.jsonl\`。采集器拒绝覆盖已存在的输出文件；再次采集时请把 JSONL 和转换结果都改成新的名称。文件路径是相对于当前终端目录 `D:\Mima\vitac\Visuo` 的。

离线转换器只读取保存的 JSONL，按暂定的逐测点 Fz 之和阈值和双帧防抖生成逐帧二值接触及状态切换事件。它会验证模块顺序 `[13,17]`，保留模块编号和时间戳，**不访问串口设备**。上述 1,468 帧记录中，13 号模块约在 169.44 秒开始接触，17 号在 170.42 秒开始接触；两者均在 172.02 秒退出接触、172.88 秒再次进入、177.64 秒再次退出，最后的接触向量为 `[0,0]`。仍须单独标注物理传感器到模块编号及 URDF 触觉垫的映射。

如果要按明确时间阶段采集按压／松开数据，可使用交互式监视器。它会在终端中依次提示空载、按第一块、松开、按第二块、松开；每个阶段按 Enter 后采集六秒。它保存带时间戳、模块编号、合力和逐测点各轴汇总的 JSONL，同样拒绝覆盖已有文件：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-monitor --port COM5 --phase-seconds 6 --output examples\generated\gen3_press_release.jsonl
```

### 实时查看触觉数据

在 VS Code 的 PowerShell 终端运行：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-live --port COM5 --http-port 8765
```

启动后在本机浏览器打开 `http://127.0.0.1:8765`，结束时在终端按 `Ctrl+C`。保持两块触面空载约 1 秒，点 **设为空载零点**。程序用最近五帧的逐分量中位数作为软件零点。

实时页面检查合力 Fx/Fy/Fz、每个测点的 Fx/Fy/Fz 和测点 Fz 总和。任一项相对零点变化达到 0.1 N，采到一帧就显示接触。连续两帧回到零点时显示释放。原始读数以 0.1 N 为步进，空载跳一档也可能触发。可用 `--on-threshold` 和 `--off-threshold` 调整实时阈值。

热图按测点编号显示各点三轴中的最大变化。0 N 为深蓝，0.1 N 为亮蓝，0.2 N 为橙色，0.3 N 及以上为红色。趋势图的纵轴在小力值时每格 0.02 N，随近期峰值增大自动调整刻度。合力从独立寄存器读取，只有合力变化时，接触状态可以变化而热图保持原色。全部测点 Fz 同时读到 25.5 N 时，页面会报采样错误。该命令会占用 `COM5`，服务仅监听本机 `127.0.0.1`。
