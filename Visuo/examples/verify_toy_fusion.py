"""Reproduce the synthetic box comparison with the public fusion CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    example = project / "examples" / "generated"
    ground_truth = np.eye(4)
    cli = [sys.executable, "-m", "visuo.cli"]
    fuse_args = [
        "fuse",
        "--sdf", str(example / "object_box_sdf.npz"),
        "--hand", str(example / "hand.json"),
        "--frame", str(example / "frame.json"),
    ]
    cases = [
        ("Vision only", ["--weight-tactile", "0", "--weight-penetration", "0"]),
        ("Vision + non-penetration", ["--weight-tactile", "0"]),
        ("Vision + tactile + non-penetration", []),
    ]

    print("Synthetic box (80 x 60 x 50 mm), ground truth at [0, 0, 0] mm")
    print(f"{'Configuration':<36} {'X (mm)':>9} {'Y (mm)':>9} {'Z (mm)':>9} {'ADD-S (mm)':>12}")
    with TemporaryDirectory() as directory:
        truth_path = Path(directory) / "truth.txt"
        estimate_path = Path(directory) / "estimate.txt"
        np.savetxt(truth_path, ground_truth)
        for label, options in cases:
            output = subprocess.check_output([*cli, *fuse_args, *options], cwd=project, text=True)
            estimate = np.asarray(json.loads(output)["pose_base_object"], dtype=float)
            np.savetxt(estimate_path, estimate)
            metrics = subprocess.check_output(
                [
                    *cli, "evaluate", "--mesh", str(example / "object_box.stl"),
                    "--estimated", str(estimate_path), "--ground-truth", str(truth_path),
                ],
                cwd=project,
                text=True,
            )
            x, y, z = estimate[:3, 3] * 1000
            error_mm = json.loads(metrics)["add_s_m"] * 1000
            print(f"{label:<36} {x:9.2f} {y:9.2f} {z:9.2f} {error_mm:12.2f}")


if __name__ == "__main__":
    main()
