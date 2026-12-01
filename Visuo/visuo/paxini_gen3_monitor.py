"""Interactive, read-only GEN3 press/release recording."""

from __future__ import annotations

import json
from pathlib import Path
import time

from .paxini_gen3_high_speed import (
    Gen3HighSpeedBoard,
    REG_DISTRIBUTED_FORCE_BASE,
    REG_RESULTANT_FORCE_BASE,
    FINGER_MODULE_COUNT,
    FINGER_MODULE_WINDOW_BYTES,
    RESULTANT_FORCE_BYTES,
    decode_distributed_forces,
    decode_resultant_force,
)


PHASES = (
    ("idle_before", "Release both sensors"),
    ("press_first", "Press the FIRST sensor face"),
    ("release_first", "Release both sensors"),
    ("press_second", "Press the SECOND sensor face"),
    ("release_second", "Release both sensors"),
)


def sample_modules(board: Gen3HighSpeedBoard, point_counts: dict[int, int]) -> dict:
    """Read a force vector and the taxel grid for each fixed module index."""
    modules = {}
    for index, count in point_counts.items():
        raw_force = board.read_register(
            REG_RESULTANT_FORCE_BASE + index * RESULTANT_FORCE_BYTES,
            RESULTANT_FORCE_BYTES,
        )
        raw_points = board.read_register(
            REG_DISTRIBUTED_FORCE_BASE + index * FINGER_MODULE_WINDOW_BYTES,
            count * 3,
        )
        points = decode_distributed_forces(raw_points, count)
        modules[str(index)] = {
            "resultant_force_n": list(decode_resultant_force(raw_force)),
            "taxel_axis_sum_n": [sum(point[axis] for point in points) for axis in range(3)],
            "taxel_axis_max_abs_n": [max(abs(point[axis]) for point in points) for axis in range(3)],
        }
    return modules


def record_unattended(
    board: Gen3HighSpeedBoard,
    output: str | Path,
    *,
    duration_s: float = 180.0,
    clock=time.monotonic,
) -> int:
    """Record continuous read-only samples while the user presses sensors."""
    if duration_s <= 0:
        raise ValueError("duration_s must be positive")
    snapshot = board.read_snapshot()
    indices = snapshot["module_indices"]
    if len(indices) != 2 or any(not 0 <= index < FINGER_MODULE_COUNT for index in indices):
        raise ValueError("recorder requires two active finger modules")
    point_counts = {item["index"]: item["point_count"] for item in snapshot["modules"]}
    if list(point_counts) != indices:
        raise ValueError("module metadata order does not match active-module order")
    if any(count <= 0 or count * 3 > FINGER_MODULE_WINDOW_BYTES for count in point_counts.values()):
        raise ValueError("invalid distributed-force point count")

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "type": "metadata", "protocol": snapshot["protocol"],
            "firmware": snapshot["firmware"], "module_indices": indices,
            "point_counts": point_counts, "duration_s": duration_s,
        }) + "\n")
        stream.flush()
        started = clock()
        while clock() - started < duration_s:
            row = {
                "type": "sample", "elapsed_s": round(clock() - started, 3),
                "timestamp_unix_s": time.time(),
                "modules": sample_modules(board, point_counts),
            }
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            count += 1
    return count


def record_press_sequence(
    board: Gen3HighSpeedBoard,
    output: str | Path,
    *,
    phase_seconds: float = 6.0,
    input_fn=input,
    print_fn=print,
    clock=time.monotonic,
) -> int:
    """Record five user-marked phases as JSONL; existing files are preserved."""
    if phase_seconds <= 0:
        raise ValueError("phase_seconds must be positive")
    snapshot = board.read_snapshot()
    indices = snapshot["module_indices"]
    if len(indices) != 2 or any(not 0 <= index < FINGER_MODULE_COUNT for index in indices):
        raise ValueError("monitor requires two active finger modules")
    point_counts = {item["index"]: item["point_count"] for item in snapshot["modules"]}
    if list(point_counts) != indices:
        raise ValueError("module metadata order does not match active-module order")
    if any(count <= 0 or count * 3 > FINGER_MODULE_WINDOW_BYTES for count in point_counts.values()):
        raise ValueError("invalid distributed-force point count")

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps({
            "type": "metadata", "protocol": snapshot["protocol"],
            "firmware": snapshot["firmware"], "module_indices": indices,
            "point_counts": point_counts, "phase_seconds": phase_seconds,
        }) + "\n")
        print_fn(f"Modules: {indices}; recording to {path}")
        for phase, prompt in PHASES:
            input_fn(f"{prompt}. Press Enter to START {phase} ({phase_seconds:g} s): ")
            print_fn(f"Recording {phase}...")
            started = clock()
            phase_count = 0
            next_status_s = 0.0
            while clock() - started < phase_seconds or phase_count == 0:
                row = {
                    "type": "sample", "phase": phase,
                    "elapsed_s": round(clock() - started, 3),
                    "timestamp_unix_s": time.time(),
                    "modules": sample_modules(board, point_counts),
                }
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                count += 1
                phase_count += 1
                if row["elapsed_s"] >= next_status_s:
                    readings = " | ".join(
                        f"{index}: Fx={data['resultant_force_n'][0]:+.1f} "
                        f"Fy={data['resultant_force_n'][1]:+.1f} "
                        f"Fz={data['resultant_force_n'][2]:+.1f} N"
                        for index, data in row["modules"].items()
                    )
                    print_fn(f"{row['elapsed_s']:.1f}s {readings}")
                    next_status_s = row["elapsed_s"] + 1.0
            print_fn(f"Saved {phase_count} samples for {phase}.")
    return count
