"""打包发给学生的源码快照（不含 .git / 缓存 / 本机输出）。

用法::

    python -m scripts.pack_student_release
    python -m scripts.pack_student_release --out-dir "D:/share"
"""

from __future__ import annotations

import argparse
import datetime as _dt
import fnmatch
import zipfile
from pathlib import Path

_PKG = Path(__file__).resolve().parents[1]

# 相对包根的排除规则（匹配任意层级）
_EXCLUDE_DIR_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".idea",
    ".vscode",
    "outputs",
}
_EXCLUDE_GLOBS = (
    "*.pyc",
    "*.pyo",
    "*.log",
    "*.elf",
    "*.mp4",
    "*.png",
    "ucode.elf",
    "assets/objects/dropper_1mm/*.npy",  # 可自动重建；显著减小体积
    "3D models/*.STEP",
    "3D models/*.step",
    "assets/franka_panda/generated/*.usd",
    "assets/franka_panda/generated/*.usda",
    "assets/franka_panda/generated/*.usdc",
)


def _excluded(rel: Path) -> bool:
    parts = set(rel.parts)
    if parts & _EXCLUDE_DIR_NAMES:
        return True
    s = rel.as_posix()
    for pat in _EXCLUDE_GLOBS:
        if fnmatch.fnmatch(s, pat) or fnmatch.fnmatch(rel.name, pat):
            return True
    return False


def pack(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d")
    zip_path = out_dir / f"visuo_tactile_panda_students_{stamp}.zip"
    root_name = "visuo_tactile_panda"
    n_files = 0
    total = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(_PKG.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(_PKG)
            if _excluded(rel):
                continue
            zf.write(path, arcname=f"{root_name}/{rel.as_posix()}")
            n_files += 1
            total += path.stat().st_size
    mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"[打包] {zip_path}")
    print(f"       文件 {n_files} 个，原始合计 {total / (1024 * 1024):.1f} MB，压缩后 {mb:.1f} MB")
    print("       入口说明：解压后阅读 STUDENTS.md")
    return zip_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=_PKG.parent)
    args = ap.parse_args(argv)
    pack(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
