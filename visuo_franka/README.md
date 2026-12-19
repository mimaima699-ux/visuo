# Franka Panda 接入

本目录提供 ROS Noetic 接口、PaXini 采集与触觉处理。原有算法在仓库根目录 `Visuo/`，Panda 运动学在 `visuo_tactile_panda/`。当前工作见[固定开口多位置主动触觉](FIXED_APERTURE.md)。

## 安装与离线验证

在仓库根目录使用宿主机 Python >=3.10。控制器单元测试还需 g++ 和 Eigen 3（Ubuntu：`libeigen3-dev`）。需要历史实机记录或特定现场脚本的测试在缺少对应文件时跳过。

```bash
bash visuo_franka/setup.sh
./visuo_franka/python.sh -m pytest visuo_franka/tests Visuo/tests -q
./visuo_franka/python.sh -m pytest visuo_tactile_panda/tests/test_tactile_sensor.py visuo_tactile_panda/tests/test_metrics.py -q
```

依赖安装在 `.deps/`。ROS Noetic 侧使用容器内已有 Python 3.8 与 ROS 依赖，不能加载宿主机 `.deps`。离线测试使用模拟数据与通信，不表示硬件部署或实机运动已验证。

## 入口

- `tactile_capture.py`：采集两侧三轴力与二值接触。`tactile_binding.py` 将实际端口映射到逻辑侧 13/17，检查固件和每侧 135 个测点。换接口后需独立核对物理侧。
- `tactile_dashboard.sh`：本地实时网页；通过同设备互斥锁与采集器共享数据。运行 `bash visuo_franka/tactile_dashboard.sh --help` 查看选项。
- `gripper_probe.py`、`probe_once.sh`、`probe_until_contact.sh`：触觉监测与有界闭合，任意一侧接触或数据异常时停止。默认入口预检，明确传入 `--execute` 才执行。
- `release_gripper.py`、`return_home.py`、`ros_bridge.py`：夹爪释放、回位与轨迹接口。
- `plan.py`：根据机器人状态与明确目标生成关节轨迹。
- `tactile_pose.py`、`tactile_local.py`、`tactile_registration.py`、`tactile_layout_check.py`：离线接触几何、CAD候选配准与测点布局分析。
- `record_centering_axis.py`、`tactile_centering.py`：只读方向记录及离线对中方案。

各 Python 入口通过 `./visuo_franka/python.sh visuo_franka/<入口>.py --help` 查看参数。Noetic 接口需在有对应 ROS 包的环境运行。Docker 与 launch 位于 `calibration_handoff_20261017/`。日志写入其 `results/`，不纳入版本控制。

运行前配置真实机器人地址、arm_id和模块对应；空间几何必须使用经过验证的测点坐标、安装外参与物体模型。未标定配置及离线候选不得直接作为运动目标。控制补丁需在目标 Noetic 环境编译并完成现场验证。

## 2026-12 新增入口

现场型号为 GEN4 GR-M2824。历史协议与 schema 中的 GEN3 名称为兼容旧高速板接口保留，不用于判断传感器代际；135点的板端顺序及安装外参需要另行核对。

- `vision_capture.sh`：RealSense RGB与只读ROS位姿同步采集；`--camera-only`仅采相机。通过 `--help` 查看参数。
- `vision_calibrate.py`：固定相机、标定板固定于末端条件下的离线标定；需要明确确认安装条件，输出保持未验证候选。
- `capture_static_contact.sh`、`export_local_contacts.py`：同步静态触觉采集及各传感器局部点导出。已接触时使用有效的既有空载基线，不能重新归零。
- `close_until_patch.sh`：有界闭合并累计双侧动态响应；默认预检，`--execute`才执行。双侧重复响应后停止加深，数据异常、无进展或过载中止。采集目标完成不表示完整物体位姿可观。
- `active_touch.py`及构建/准备脚本：专用阻抗试压控制器，含启动握手、心跳与运动边界；需先在目标Noetic镜像编译并完成现场验证。
- `build_mount_candidate.py`与HTML模板：根据本机测量/候选坐标/已有采集回放安装假设。输入默认位于本机 `results/`，不随仓库发布；缺少输入时需自行准备，输出不可用于控制。
- `isaac.sh`、`install_isaac_linux.sh`、`validate_isaac_*.py`：隔离仿真环境及两种独立验证。目标CAD需要自行放置于 `pose6d_share/models/cad/zhu_pian.obj`（毫米）。理想网格接触配准与PhysX方块力测试各自验证不同部分。
- `read_robot_now.sh`：只读状态与失败诊断，不自动恢复控制。

相机SDK依赖见 `requirements-camera.txt`。相机采集使用匹配的NumPy/OpenCV/SciPy；不要把宿主机依赖加入Noetic或Isaac环境。仿真环境可通过 `ISAAC_ENV_DIR` 指定。原始数据、模型权重、环境和安装测量均不随代码上传。
