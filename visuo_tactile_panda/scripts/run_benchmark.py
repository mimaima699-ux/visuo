"""
跨噪声/遮挡的基准评测脚本。

用法:
  python -m scripts.run_benchmark
  python -m scripts.run_benchmark --objects 005_tomato_soup_can 025_mug --steps 80
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from benchmarks.runner import BenchmarkRunner
from configs.defaults import load_config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="视触觉位姿估计基准评测")
    parser.add_argument("--objects", nargs="*", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--output", default=None, help="输出目录")
    parser.add_argument(
        "--methods", nargs="*", default=None,
        help="vis / vis_pen / vis_tac_pen",
    )
    args = parser.parse_args(argv)

    cfg = load_config()

    if args.steps is not None:
        cfg["benchmark"]["num_steps"] = args.steps
    if args.methods is not None:
        cfg["benchmark"]["methods"] = args.methods
    if args.output is not None:
        cfg["benchmark"]["output_dir"] = args.output

    runner = BenchmarkRunner(config=cfg, gui=args.gui)
    results = runner.run_all(objects=args.objects)

    # 汇总 JSON
    out_dir = Path(cfg["benchmark"]["output_dir"])
    if not out_dir.is_absolute():
        out_dir = _PKG_ROOT / out_dir
    summary = []
    for res in results:
        entry = {"object": res.object_name, "methods": {}}
        for name, tr in res.methods.items():
            import numpy as np
            adds = np.asarray(tr.add_s)
            entry["methods"][name] = {
                "mean_add_s_mm": float(adds.mean() * 1000),
                "max_add_s_mm": float(adds.max() * 1000),
                "final_add_s_mm": float(adds[-1] * 1000) if len(adds) else None,
            }
        summary.append(entry)
        print(f"\n=== {res.object_name} ===")
        for m, stats in entry["methods"].items():
            print(
                f"  {m:12s}  mean={stats['mean_add_s_mm']:.2f} mm  "
                f"max={stats['max_add_s_mm']:.2f} mm"
            )

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\n[完成] 汇总写入 {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
