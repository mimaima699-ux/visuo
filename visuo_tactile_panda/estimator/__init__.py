"""Theseus 因子图位姿估计器。"""

__all__ = ["VisuoTactilePoseEstimator", "ObjectSDF", "load_or_create_sdf"]


def __getattr__(name: str):
    if name == "VisuoTactilePoseEstimator":
        from .graph_solver import VisuoTactilePoseEstimator
        return VisuoTactilePoseEstimator
    if name == "ObjectSDF":
        from .sdf_utils import ObjectSDF
        return ObjectSDF
    if name == "load_or_create_sdf":
        from .sdf_utils import load_or_create_sdf
        return load_or_create_sdf
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
