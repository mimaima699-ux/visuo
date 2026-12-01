"""视觉与触觉观测仿真。"""

__all__ = ["VisionPoseSimulator", "TactileObservationSimulator"]


def __getattr__(name: str):
    if name == "VisionPoseSimulator":
        from .vision_sim import VisionPoseSimulator
        return VisionPoseSimulator
    if name == "TactileObservationSimulator":
        from .tactile_sim import TactileObservationSimulator
        return TactileObservationSimulator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
