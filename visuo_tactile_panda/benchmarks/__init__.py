"""评估指标与基准实验。"""

from .metrics import add, add_s, compute_pose_error_metrics

__all__ = ["add", "add_s", "compute_pose_error_metrics", "BenchmarkRunner"]


def __getattr__(name: str):
    if name == "BenchmarkRunner":
        from .runner import BenchmarkRunner
        return BenchmarkRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
