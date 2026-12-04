# Visuo

视觉触觉位姿估计算法、Panda 仿真与 Franka Panda 接入代码。

- [算法说明](Visuo/README.zh-CN.md)
- [Panda 仿真](visuo_tactile_panda/README.md)
- [Franka 接入与离线测试](visuo_franka/README.md)

新增 `visuo_franka/` 提供 PaXini GEN3 采集、触觉点阵网页、夹爪接触停止、轨迹接口及离线几何分析。`calibration_handoff_20261017/` 包含 ROS Noetic 源码、Docker 脚本、launch 和运行配置。

新增D455同步采集/离线标定、双侧动态触觉采集、阻抗试压控制器、安装候选回放与Isaac验证入口，见 [Franka说明](visuo_franka/README.md)。独立视觉工具见 [pose6d_share](pose6d_share/README.md)。模型权重、目标CAD、测量文件和运行结果需在本机另行准备。
