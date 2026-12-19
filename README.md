# Visuo

视觉触觉位姿估计算法、Panda 仿真与 Franka Panda 接入代码。

- [算法说明](Visuo/README.zh-CN.md)
- [Panda 仿真](visuo_tactile_panda/README.md)
- [Franka 接入与离线测试](visuo_franka/README.md)

## 2026-12-18：从单位置接触到多位置主动触觉

单个位置反复采样，往往只能观察同一小块表面。新流程保持夹爪开口不变，让机械臂换位试探固定物体。程序把同步触点换算到基座坐标系，生成稀疏点云，再比较多个 CAD 位姿候选，选择下一处有助于区分候选的接触位置。

- [多位置采集、离线仿真与验证进度](visuo_franka/FIXED_APERTURE.md)
- [触点与位姿候选](visuo_franka/adaptive_touch.py) · [自主选点](visuo_franka/fixed_aperture_planner.py) · [连续控制](visuo_franka/fixed_aperture_run.py)

目前已实现并离线验证换位、试探、退离和重新选点。实机原位保持结束后仍有偏移，尚未通过连续空载往返验证，也未在实机上验证完整的多位置采点与 6D 位姿估计。下一步先验证空载往返与多位置点云，再引入视觉初值做视触融合对比。

## 其他模块

`visuo_franka/` 提供 PaXini GEN4 GR-M2824 采集、触觉点阵网页、夹爪接触停止、轨迹接口及离线几何分析。`calibration_handoff_20261017/` 包含 ROS Noetic 源码、Docker 脚本、launch 和运行配置。

新增D455同步采集/离线标定、双侧动态触觉采集、阻抗试压控制器、安装候选回放与Isaac验证入口，见 [Franka说明](visuo_franka/README.md)。独立视觉工具见 [pose6d_share](pose6d_share/README.md)。模型权重、目标CAD、测量文件和运行结果需在本机另行准备。
