"""默认配置字典（无 PyYAML 时作为回退）。"""

DEFAULT_CONFIG = {
    "simulation": {
        "backend": "isaac",
        "timestep": 0.002,
        "gravity": [0.0, 0.0, -9.81],
        "gui": False,
    },
    "robot": {
        "name": "fer",
        "urdf": "assets/franka_panda/generated/fer_franka_hand_with_paxini.urdf",
        "usd": "assets/franka_panda/generated/fer_franka_hand_with_paxini.usd",
        "joint_prefix": "fer_",
        "base_position": [0.0, 0.0, 0.0],
        "home_joints": [0.0, -0.6, 0.0, -2.2, 0.0, 1.6, 0.785],
        "grasp_object_position": [0.50, 0.0, 0.10],
    },
    "tactile": {
        "model": "px6ax_gen4",
        "pad_size": [0.022, 0.036],
        "pad_thickness": 0.004,
        "taxel_spacing": 0.002,
        "contact_force_threshold": 0.05,
    },
    "vision": {
        "camera_position": [0.55, 0.0, 0.55],
        "camera_target": [0.45, 0.0, 0.15],
        "translation_noise_std": 0.005,
        "rotation_noise_std": 0.03,
        "occlusion_dropout_threshold": 0.60,
    },
    "estimator": {
        "damping": 0.02,
        "max_iterations": 15,
        "welsch_c": 1.0,
        "weight_vis": 1.0,
        "weight_tac": 10.0,
        "weight_pen": 50.0,
        "device": "cpu",
    },
    "sdf": {
        "resolution": 128,
        "padding": 0.05,
    },
    "benchmark": {
        "objects": [
            "005_tomato_soup_can",
            "006_mustard_bottle",
            "025_mug",
            "011_banana",
        ],
        "methods": ["vis", "vis_pen", "vis_tac_pen"],
        "trajectory": "grasp_and_rotate",
        "num_steps": 120,
        "output_dir": "outputs/benchmark",
    },
}


def load_config(path=None):
    """优先 YAML，失败则回退 DEFAULT_CONFIG。"""
    from pathlib import Path
    import copy

    if path is None:
        path = Path(__file__).with_name("default.yaml")
    else:
        path = Path(path)
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except Exception:
        return copy.deepcopy(DEFAULT_CONFIG)
