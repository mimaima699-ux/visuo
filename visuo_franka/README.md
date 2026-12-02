# Franka Panda 接入

本目录提供 ROS Noetic 接口、PaXini GEN3 采集与触觉处理。原有算法在仓库根目录 `Visuo/`，Panda 运动学在 `visuo_tactile_panda/`。

## 安装与离线验证

在仓库根目录使用宿主机 Python >=3.10：

```bash
bash visuo_franka/setup.sh
./visuo_franka/python.sh -m pytest visuo_franka/tests Visuo/tests -q
./visuo_franka/python.sh -m pytest visuo_tactile_panda/tests/test_tactile_sensor.py visuo_tactile_panda/tests/test_metrics.py -q
```

依赖安装在 `.deps/`。ROS Noetic 侧使用容器内已有 Python 3.8 与 ROS 依赖，不能加载宿主机 `.deps`。离线测试使用模拟数据与通信，不表示硬件部署或实机运动已验证。

## 入口

- `tactile_capture.py`：采集模块13/17的三轴力与二值接触。
- `tactile_dashboard.sh`：本地实时网页；通过同设备互斥锁与采集器共享数据。运行 `bash visuo_franka/tactile_dashboard.sh --help` 查看选项。
- `gripper_probe.py`、`probe_once.sh`、`probe_until_contact.sh`：触觉监测与有界闭合，任意一侧接触或数据异常时停止。默认入口预检，明确传入 `--execute` 才执行。
- `release_gripper.py`、`return_home.py`、`ros_bridge.py`：夹爪释放、回位与轨迹接口。
- `plan.py`：根据机器人状态与明确目标生成关节轨迹。
- `tactile_pose.py`、`tactile_local.py`、`tactile_registration.py`、`tactile_layout_check.py`：离线接触几何、CAD候选配准与测点布局分析。
- `record_centering_axis.py`、`tactile_centering.py`：只读方向记录及离线对中方案。

各 Python 入口通过 `./visuo_franka/python.sh visuo_franka/<入口>.py --help` 查看参数。Noetic 接口需在有对应 ROS 包的环境运行。Docker 与 launch 位于 `calibration_handoff_20261017/`。日志写入其 `results/`，不纳入版本控制。

运行前配置真实机器人地址、arm_id和模块对应；空间几何必须使用经过验证的测点坐标、安装外参与物体模型。未标定配置及离线候选不得直接作为运动目标。控制补丁需在目标 Noetic 环境编译并完成现场验证。
