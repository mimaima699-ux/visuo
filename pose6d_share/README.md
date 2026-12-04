# RGB-D 分割与已知CAD位姿工具

使用RealSense对齐深度、Ultralytics分割与Open3D已知CAD配准。默认分割模型为 `ft32_l`，该模型本身不直接输出6D位姿。彩色与深度配置均为1280×720@30。

## 环境

建议使用独立Python 3.11环境，依赖见 `requirements-linux.txt`；`requirements-linux.lock.txt`记录软件版本。PyTorch和torchvision的CUDA 12.8版本从官方PyTorch wheel源安装，再安装其余依赖。支持情况取决于GPU与驱动。不要混用ROS/Isaac的PYTHONPATH。

将环境放在 `pose6d_share/.venv/`，然后在仓库根目录运行：

```bash
bash pose6d_share/vision_python.sh pose6d_share/check_env.py
bash pose6d_share/启动视觉.sh
```

Tk界面还需要系统Tk运行库。Windows入口与通用依赖文件保留供相应平台配置。

## 外部资产与结果

- 自行准备根目录 `ft32_l.pt`；旧模型可放在 `models/ft1201_strong.pt`。
- 自行准备 `models/cad/zhu_pian.obj`，CAD原始单位按毫米处理。
- 模型、CAD和采集数据未随本次代码发布。运行输出在 `runtime/`、`captures/`。
- `verify_environment.py --output 新目录 [--camera]`检查实际CUDA运算、分割、CAD后端及可选RGB-D；没有本地历史照片时使用空白图预热，不构成目标识别验证。

输出为相机坐标系候选。基座转换需要经过独立验证的匹配外参；分割成功、CAD自配准和低残差均不等于实物完整位姿精度已验证。
