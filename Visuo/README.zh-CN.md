# 视觉-触觉物体位姿估计复现

本项目按 Mack 等人在 ICRA 2025 论文中的公式，复现**视觉位姿、二值触觉接触和非穿透几何约束的融合优化**。输入是物体三维网格、手部 URDF 与触觉垫片尺寸、每帧关节角、16 路接触状态和视觉 6D 位姿；输出是融合后的 4×4 物体位姿矩阵。

实现包含：物体网格到 SDF、1 mm 垫片表面采样、URDF 正向运动学、三个因子的残差、Welsch 鲁棒损失、SE(3) 位姿优化、连续帧跟踪和 ADD-S 评价。代码使用 NumPy/SciPy 实现 LM 风格求解器，**没有宣称与作者未公开的 Theseus 实现逐行一致**。

## 安装和运行

在 PowerShell 中运行：

```powershell
cd D:\Mima\vitac\Visuo
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m pytest tests --ignore=tests/_pytest_tmp -q
```

运行内置的合成盒体示例：

```powershell
.\.venv\Scripts\python.exe examples\make_toy_data.py
.\.venv\Scripts\python.exe -m visuo.cli build-sdf --mesh examples\generated\object_box.stl --output examples\generated\object_box_sdf.npz --resolution 64
.\.venv\Scripts\python.exe -m visuo.cli fuse --sdf examples\generated\object_box_sdf.npz --hand examples\generated\hand.json --frame examples\generated\frame.json --output examples\generated\result.json
```

结果保存在 `examples/generated/result.json`。示例使用三个固定垫片，只用于验证流程。论文实验使用 16 个垫片和 $128^3$ SDF；构建论文分辨率时省略 `--resolution 64` 即可。

## 输入数据

`hand.json` 中配置 URDF 路径、基座 link 名称和每块触觉垫片的所属 link、宽度、长度及局部位姿。`frame.json` 中配置 `visual_pose_base_object`、`joint_positions` 和与垫片顺序一致的 `contacts`。具体 JSON 示例及各字段说明见 [主 README](README.md)。距离单位统一为米，角度为弧度。

视觉位姿与垫片点必须在**同一手部基座坐标系**。若 FoundationPose 输出相机系位姿，需先计算

$$T_{\mathrm{base,object}}=T_{\mathrm{base,camera}}T_{\mathrm{camera,object}}.$$

`import-foundationpose` 命令可将 FoundationPose 保存的 4×4 TXT 位姿与已标定的相机外参组合，写入融合用的帧 JSON。它不负责安装或运行 FoundationPose。若有多帧数据，可用 `track --frames frames.json`，每帧自动以前一帧融合结果初始化。`evaluate` 命令在有真值位姿时计算 ADD-S。

## 与论文实验的差距

论文没有公开完整融合代码、全部因子权重、实物触觉阈值和精确标定数据，因此这里的三个因子权重默认都设为 `1.0`，可通过 `--weight-visual`、`--weight-tactile`、`--weight-penetration` 调整。要复现论文的 YCB 实验，还需获取 ISyHand **v2** 的 URDF 与触觉垫片安装位姿、YCB 物体网格、相机外参、每帧传感器数据，以及 [FoundationPose](https://github.com/NVlabs/FoundationPose) 的模型和权重。当前项目能运行和验证论文提出的**融合算法结构**，不能据此声称重现论文报告的 ADD-S 数值或 13.3 Hz 速度。

## PaXini PX-6AX 触觉传感器

PX-6AX 系列能输出多点三轴力，信息比论文中每块仅有一个 0/1 信号的垫片丰富。若要**严格沿用论文的触觉残差**，可先从每个传感器模块的法向合力计算一个二值接触状态，再按 `hand.json` 的垫片顺序填写 `frame.json` 的 `contacts`。本项目提供 `paxini-baseline` 和 `paxini-contacts` 两个命令完成空载基线和滞回阈值处理；力的单位为牛顿。

示例校准文件：

```json
{
  "baseline_n": [0.0, 0.0],
  "positive_normal": [1, 1],
  "on_threshold_n": [0.5, 0.5],
  "off_threshold_n": [0.2, 0.2]
}
```

以上阈值**仅示例**，必须根据空载噪声和实际接触力标定；`positive_normal` 用 `1` 或 `-1` 表示触面受压时法向合力读数的方向。输入 `{"normal_force_n": [0.8, 0.1], "previous_contacts": [0, 0]}` 后运行：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-contacts --input forces.json --calibration calibration.json --output contacts.json
```

这一步只处理**已解码的传感器力读数**。你给出的 `PXK47P00049`、`PXK49C00030` 更像设备 SN 码，无法仅凭它们确定是 GEN3/GEN4、具体后缀型号和通信板。可在[帕西尼 SN 查询中心](https://paxini.com/cn/developer)查询配套资料。

当前 `D:\Mima\vitac\Paxini` 中是 **GEN4 传感器资料包**，另有一份 GEN3 通信盒指南。GEN4 单路串口的 `paxini-gen4-read` 只能用于已确认的 GEN4 单路串口板；不能把它用于 GEN3 高速板。

当前设备在 `COM5` 上枚举为 USB 串行设备，并返回 **GEN3 高速通信板**的只读响应。设备固件为 `ADAPTER_FW02.32`，活动模块为 2 个，每个模块报告 135 个测点；按 GEN3 型号表推测为 `DP-L3530-Omega`，仍需以实物标签确认。代码提供 `paxini-gen3-read`：只读固件、模块状态、测点数量和各模块合力，不开启连续推送、不标定、不写寄存器。实测快照保存在 `examples/generated/gen3_snapshot.json`；合力读数会随传感器受力变化。

可加 `--distributed` 读取每个活动手指模块的测点三轴力，并输出 `distributed_force_n` 和测点 Fz 总和。该选项仍只发送读取命令；两个 135 点模块分别从寄存器 `0x2A00` 和 `0x3200` 读取 405 字节。

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-read --port COM5 --output examples\generated\gen3_snapshot.json
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-read --port COM5 --distributed --output examples\generated\gen3_distributed_snapshot.json
```

确认传感器受压方向、空载基线和阈值后，可将这份快照转为论文所需的二值接触：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-contacts --input examples\generated\gen3_snapshot.json --calibration examples\generated\gen3_calibration_example.json --output examples\generated\gen3_contacts_example.json
```

`gen3_calibration_example.json` 中的阈值只是软件演示参数。实测按压 13 号模块时，合力 Fy 从空载约 0 N 下降至约 -1.5 至 -2.2 N，松开后恢复；17 号模块的第二次按压信号较小。两次实验中合力 Fz 均为 0，分布测点 Fz 总和也未见明确接触峰，因此**当前示例不能作为真实触觉接触标定**。需要按压触面正面并记录多次空载/按压/松开数据，核实受压轴向和安装方向后，再设置阈值。现有 `paxini-contacts` 只读取顶层 `normal_force_n`，不会自动使用 Fy 或分布测点数据。

后续 180 秒连续采集共保存 1468 帧。前约 160 秒空载时，13 号模块测点 Fz 总和为 0.3–0.6 N，17 号为 0.1–0.3 N，两块合力 Fz 都为 0。约 169–178 秒出现明显按压：13 号合力 Fz 最高 7.9 N，17 号最高 6.7 N；测点 Fz 总和分别最高 19.4 N 和 15.0 N。17 号在另一段测点 Fz 升高时合力 Fz 仍为 0，故接触判据优先考虑测点 Fz 总和。当前记录没有手动阶段标记，两个模块的受力时段重叠，尚不能确认实物到模块编号的对应关系。可试用绝对测点总和开启 1.0 N、关闭 0.8 N，并要求连续两帧越阈；这只是当前记录的候选值，需单独按压每块复核。

已提供独立的离线转换命令，使用测点 Fz 总和、滞回阈值和连续两帧确认，将保存的 JSONL 转成逐帧 `contacts` 和开关事件。默认严格核对模块顺序 `[13,17]`，输出中保留模块编号和时间戳。若从单帧快照转换，则不具备连续帧去抖能力。两种命令都不访问设备：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-contact-recording --input capture.jsonl --output contacts.json
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-contact-snapshot --input examples\generated\gen3_distributed_snapshot.json --output snapshot_contacts.json
```

实测 1468 帧转换的接触事件约为：13 号在 169.44 秒开启，17 号在 170.42 秒开启，双方在 172.02 秒关闭；双方在 172.88 秒再次开启，并在 177.64 秒关闭。最终输出 `[0,0]`。由于记录没有动作标签，不能把这组事件直接解释为两块实物传感器的独立按压测试。接入论文融合优化前，还必须把模块编号映射到手部 URDF 中的垫片顺序。

为避免聊天回复与采样时间错位，可在本机 PowerShell 运行交互式采集。命令会依次提示 `idle_before`（双传感器空载）、`press_first`（按第一块正面）、`release_first`（松开）、`press_second`（按第二块正面）、`release_second`（松开）；准备好每个动作后按 Enter，随后记录 6 秒。输出是每行一帧的 JSONL，包含模块编号、时间戳、合力三轴和分布测点三轴统计。若输出文件已存在，命令会报错，避免覆盖实测数据。

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-monitor --port COM5 --phase-seconds 6 --output examples\generated\gen3_press_release.jsonl
```

这项采集只读寄存器，不触发设备标定。完成后对比各阶段的力值范围，再选择稳定的接触判据；不能仅凭一次 Fy 变化就认定它是法向力。

如果 Codex 的终端窗口没有显示，可由程序在后台持续采集 180 秒，无须在窗口中按 Enter：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-record --port COM5 --duration 180 --output capture.jsonl
```

采集开始后，先保持双传感器空载，再依次按压和松开两块传感器，每次保持数秒。JSONL 逐帧写入并刷新；即使采集提前停止，已记录的帧仍保留。输出文件必须是新路径。
在 VS Code 终端输入命令时，输出文件名应以 `.jsonl` 结尾，末尾不要再加反斜杠。纯触觉命令会按需加载依赖，不会在启动时导入三维网格库 `trimesh`。

## 实时触觉页面

在 VS Code 的 PowerShell 终端运行：

```powershell
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen3-live --port COM5 --http-port 8765
```

浏览器打开 `http://127.0.0.1:8765`，即可看到两块模块的三轴合力、135 点 Fz 编号热图、Fz 总和、暂定接触状态和近期曲线。热图按测点索引排列，**不代表真实空间位置**；仅在本机监听且只发送寄存器读取请求。关闭时在运行命令的终端按 `Ctrl+C`。该页面占用 `COM5`，不能与采集或厂商上位机同时使用。

如果以后接入已确认的 GEN4 单路串口板，先在设备管理器确认对应的 USB 串口，再执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[serial]"
.\.venv\Scripts\python.exe -m visuo.cli paxini-gen4-read --port COMx --output force.json
```

读取结果中的 `normal_force_n` 可直接作为 `paxini-contacts` 输入；校准阈值后得到论文算法所需的二值接触。使用阵列坐标直接估计接触点是后续可扩展方向，但那会改变论文的低分辨率触觉模型。


