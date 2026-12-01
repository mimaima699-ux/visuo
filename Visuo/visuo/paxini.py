"""Convert PX-6AX normal-force readings into paper-style binary contacts.

The sensor reports richer force arrays; the original paper's factor requires
one contact bit per pad. Thresholds and sign must be calibrated for each mount.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ContactCalibration:
    baseline_n: np.ndarray
    positive_normal: np.ndarray
    on_threshold_n: np.ndarray
    off_threshold_n: np.ndarray

    @classmethod
    def from_dict(cls, data: dict, count: int) -> "ContactCalibration":
        def values(key: str, default=None) -> np.ndarray:
            raw = data.get(key, default)
            if raw is None:
                raise ValueError(f"Missing calibration field {key!r}")
            array = np.asarray(raw, dtype=float)
            if array.shape == ():
                array = np.full(count, float(array))
            if array.shape != (count,) or not np.isfinite(array).all():
                raise ValueError(f"{key} must have {count} finite values")
            return array

        baseline = values("baseline_n", 0.0)
        positive = values("positive_normal", 1.0)
        on = values("on_threshold_n")
        off = values("off_threshold_n", data.get("on_threshold_n"))
        if not np.all(np.isin(positive, [-1, 1])):
            raise ValueError("positive_normal entries must be +1 or -1")
        if np.any(off < 0) or np.any(on <= 0) or np.any(off > on):
            raise ValueError("Require 0 <= off_threshold_n <= on_threshold_n and on > 0")
        return cls(baseline, positive, on, off)


def contact_bits(
    normal_force_n: Sequence[float], calibration: ContactCalibration,
    previous: Sequence[int] | None = None,
) -> list[int]:
    """Apply baseline subtraction and per-module Schmitt thresholds."""
    force = np.asarray(normal_force_n, dtype=float)
    count = len(calibration.baseline_n)
    if force.shape != (count,) or not np.isfinite(force).all():
        raise ValueError(f"normal_force_n must have {count} finite readings")
    if previous is None:
        active = np.zeros(count, dtype=bool)
    else:
        old = np.asarray(previous)
        if old.shape != (count,) or np.any((old != 0) & (old != 1)):
            raise ValueError("previous must contain one binary state per sensor")
        active = old.astype(bool)
    corrected = (force - calibration.baseline_n) * calibration.positive_normal
    active = np.where(active, corrected >= calibration.off_threshold_n,
                      corrected >= calibration.on_threshold_n)
    return active.astype(int).tolist()


def calibrate_baseline(unloaded_samples_n: Sequence[Sequence[float]]) -> list[float]:
    """Average several unloaded force samples, preserving sensor order."""
    samples = np.asarray(unloaded_samples_n, dtype=float)
    if samples.ndim != 2 or min(samples.shape) < 1 or not np.isfinite(samples).all():
        raise ValueError("unloaded_samples_n must be a nonempty finite (frames, sensors) array")
    return samples.mean(axis=0).tolist()
