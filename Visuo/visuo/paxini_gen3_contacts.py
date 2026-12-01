"""Offline, provisional contacts from GEN3 distributed normal forces."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .paxini_gen3_high_speed import FINGER_MODULE_COUNT


DEFAULT_MODULE_INDICES = (13, 17)
# Lower provisional thresholds improve response to light contact while staying
# above the measured unloaded sums (about 0.6 N on module 13 and 0.3 N on 17).
DEFAULT_ON_THRESHOLD_N = 0.8
DEFAULT_OFF_THRESHOLD_N = 0.5
DEFAULT_DEBOUNCE_FRAMES = 2


def _module_indices(value: object, *, expected: tuple[int, ...] | None = None) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("module_indices must be a nonempty list")
    if any(type(index) is not int or not 0 <= index < FINGER_MODULE_COUNT for index in value):
        raise ValueError("module_indices must contain finger-module IDs in 0..19")
    indices = tuple(value)
    if len(set(indices)) != len(indices):
        raise ValueError("module_indices contains duplicates")
    if expected is not None and indices != expected:
        raise ValueError(f"module order {indices} does not match expected {expected}")
    return indices


def _normal_force(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a nonnegative finite number")
    force = float(value)
    if not math.isfinite(force) or force < -1e-9:
        raise ValueError(f"{name} must be a nonnegative finite number")
    return max(0.0, force)


def _force_vector(value: object, name: str) -> float:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must contain [Fx, Fy, Fz]")
    return _normal_force(value[2], f"{name}[2]")


class Gen3ContactDetector:
    """Per-module hysteresis with independent on/off consecutive-frame counts."""

    def __init__(
        self, module_indices: tuple[int, ...], *,
        on_threshold_n: float = DEFAULT_ON_THRESHOLD_N,
        off_threshold_n: float = DEFAULT_OFF_THRESHOLD_N,
        on_frames: int = DEFAULT_DEBOUNCE_FRAMES,
        off_frames: int = DEFAULT_DEBOUNCE_FRAMES,
    ):
        _module_indices(list(module_indices))
        on_threshold_n = _normal_force(on_threshold_n, "on_threshold_n")
        off_threshold_n = _normal_force(off_threshold_n, "off_threshold_n")
        if off_threshold_n >= on_threshold_n:
            raise ValueError("off_threshold_n must be below on_threshold_n")
        if type(on_frames) is not int or on_frames < 1:
            raise ValueError("on_frames must be a positive integer")
        if type(off_frames) is not int or off_frames < 1:
            raise ValueError("off_frames must be a positive integer")
        self.module_indices = module_indices
        self.on_threshold_n = on_threshold_n
        self.off_threshold_n = off_threshold_n
        self.on_frames = on_frames
        self.off_frames = off_frames
        self.contacts = [0] * len(module_indices)
        self._pending = [0] * len(module_indices)

    def update(self, forces_n: list[float]) -> list[int]:
        if len(forces_n) != len(self.module_indices):
            raise ValueError("force count does not match module_indices")
        for position, value in enumerate(forces_n):
            force = _normal_force(value, f"module {self.module_indices[position]} Fz sum")
            if self.contacts[position] == 0:
                above = force >= self.on_threshold_n or math.isclose(
                    force, self.on_threshold_n, abs_tol=1e-6, rel_tol=0
                )
                self._pending[position] = self._pending[position] + 1 if above else 0
                if self._pending[position] >= self.on_frames:
                    self.contacts[position] = 1
                    self._pending[position] = 0
            else:
                below = force <= self.off_threshold_n or math.isclose(
                    force, self.off_threshold_n, abs_tol=1e-6, rel_tol=0
                )
                self._pending[position] = self._pending[position] + 1 if below else 0
                if self._pending[position] >= self.off_frames:
                    self.contacts[position] = 0
                    self._pending[position] = 0
        return self.contacts.copy()


def _settings(detector: Gen3ContactDetector) -> dict:
    return {
        "module_indices": list(detector.module_indices),
        "signal": "distributed_taxel_fz_sum_n",
        "threshold_status": "provisional",
        "on_threshold_n": detector.on_threshold_n,
        "off_threshold_n": detector.off_threshold_n,
        "on_frames": detector.on_frames,
        "off_frames": detector.off_frames,
    }


def _snapshot_forces(snapshot: dict, indices: tuple[int, ...]) -> list[float]:
    modules = snapshot.get("modules")
    if not isinstance(modules, list) or len(modules) != len(indices):
        raise ValueError("snapshot modules must match module_indices")
    if [module.get("index") if isinstance(module, dict) else None for module in modules] != list(indices):
        raise ValueError("snapshot module order does not match module_indices")
    forces = []
    for module in modules:
        name = f"module {module['index']}"
        points = module.get("distributed_force_n")
        if points is not None:
            if not isinstance(points, list) or not points:
                raise ValueError(f"{name} distributed_force_n must be a nonempty list")
            if "point_count" in module and module["point_count"] != len(points):
                raise ValueError(f"{name} point_count does not match distributed_force_n")
            force = sum(_force_vector(point, f"{name} point {i}") for i, point in enumerate(points))
            if "distributed_normal_sum_n" in module:
                reported = _normal_force(module["distributed_normal_sum_n"], f"{name} distributed_normal_sum_n")
                if not math.isclose(force, reported, abs_tol=1e-6):
                    raise ValueError(f"{name} distributed normal sum does not match taxels")
        elif "distributed_normal_sum_n" in module:
            force = _normal_force(module["distributed_normal_sum_n"], f"{name} distributed_normal_sum_n")
        else:
            raise ValueError(f"{name} has no distributed forces; read with --distributed")
        forces.append(force)
    return forces


def convert_snapshot(
    snapshot: dict, *, expected_module_indices: tuple[int, ...] = DEFAULT_MODULE_INDICES,
    on_threshold_n: float = DEFAULT_ON_THRESHOLD_N,
    off_threshold_n: float = DEFAULT_OFF_THRESHOLD_N,
) -> dict:
    """Classify one snapshot; a single frame cannot provide temporal debounce."""
    if snapshot.get("protocol") != "GEN3-high-speed-uart":
        raise ValueError("input is not a GEN3 high-speed snapshot")
    indices = _module_indices(snapshot.get("module_indices"), expected=expected_module_indices)
    if "active_modules" in snapshot and snapshot["active_modules"] != list(indices):
        raise ValueError("active_modules order does not match module_indices")
    detector = Gen3ContactDetector(indices, on_threshold_n=on_threshold_n,
                                   off_threshold_n=off_threshold_n, on_frames=1, off_frames=1)
    forces = _snapshot_forces(snapshot, indices)
    return {**_settings(detector), "taxel_normal_sum_n": forces,
            "contacts": detector.update(forces), "temporal_debounce_available": False}


def _recorded_forces(sample: dict, indices: tuple[int, ...]) -> list[float]:
    modules = sample.get("modules")
    if not isinstance(modules, dict) or set(modules) != {str(index) for index in indices}:
        raise ValueError("sample module IDs do not match recording metadata")
    forces = []
    for index in indices:
        module = modules[str(index)]
        if not isinstance(module, dict):
            raise ValueError(f"module {index} sample must be an object")
        forces.append(_force_vector(module.get("taxel_axis_sum_n"), f"module {index} taxel_axis_sum_n"))
    return forces


def convert_recording(
    path: str | Path, *, expected_module_indices: tuple[int, ...] = DEFAULT_MODULE_INDICES,
    on_threshold_n: float = DEFAULT_ON_THRESHOLD_N,
    off_threshold_n: float = DEFAULT_OFF_THRESHOLD_N,
    on_frames: int = DEFAULT_DEBOUNCE_FRAMES,
    off_frames: int = DEFAULT_DEBOUNCE_FRAMES,
) -> dict:
    """Convert an existing GEN3 JSONL recording without accessing the device."""
    frames = []
    events = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"blank line {line_number} in recording")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid recording JSON at line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"recording line {line_number} must be an object")
            if line_number == 1:
                if row.get("type") != "metadata" or row.get("protocol") != "GEN3-high-speed-uart":
                    raise ValueError("recording must start with GEN3 high-speed metadata")
                indices = _module_indices(row.get("module_indices"), expected=expected_module_indices)
                point_counts = row.get("point_counts")
                if not isinstance(point_counts, dict) or set(point_counts) != {str(index) for index in indices}:
                    raise ValueError("recording point_counts do not match module_indices")
                if any(type(count) is not int or count <= 0 for count in point_counts.values()):
                    raise ValueError("recording point_counts must be positive integers")
                detector = Gen3ContactDetector(
                    indices, on_threshold_n=on_threshold_n, off_threshold_n=off_threshold_n,
                    on_frames=on_frames, off_frames=off_frames,
                )
                continue
            if row.get("type") != "sample":
                raise ValueError(f"recording line {line_number} is not a sample")
            forces = _recorded_forces(row, indices)
            previous = detector.contacts.copy()
            contacts = detector.update(forces)
            frame = {"frame_index": len(frames), "taxel_normal_sum_n": forces,
                     "contacts": contacts}
            for field in ("phase", "elapsed_s", "timestamp_unix_s"):
                if field in row:
                    frame[field] = row[field]
            frames.append(frame)
            for position, (before, after) in enumerate(zip(previous, contacts)):
                if before != after:
                    event = {"frame_index": frame["frame_index"],
                             "module_index": indices[position], "contact": after}
                    for field in ("phase", "elapsed_s", "timestamp_unix_s"):
                        if field in frame:
                            event[field] = frame[field]
                    events.append(event)
    if not frames:
        raise ValueError("recording contains no samples")
    return {**_settings(detector), "frame_count": len(frames),
            "frames": frames, "events": events}
