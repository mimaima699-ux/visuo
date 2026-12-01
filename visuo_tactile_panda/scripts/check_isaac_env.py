"""检查 Isaac Sim 专用环境是否就绪。"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")


def main() -> int:
    print(f"Python: {sys.version}")
    print(f"Executable: {sys.executable}")

    try:
        import isaacsim
        print(f"[OK] isaacsim importable: {getattr(isaacsim, '__file__', isaacsim)}")
    except Exception as e:
        print(f"[FAIL] import isaacsim: {e}")
        print("请运行: powershell -File scripts\\install_isaacsim.ps1")
        return 1

    # 轻量检查：不启动完整 Kit（避免无显示环境卡死）
    mods = [
        "isaacsim.core.api",
        "isaacsim.core.prims",
        "isaacsim.asset.importer.urdf",
    ]
    for m in mods:
        try:
            __import__(m)
            print(f"[OK] {m}")
        except Exception as e:
            # 部分模块需 SimulationApp 之后才能导入
            print(f"[WARN] {m}: {e}")

    print("\n环境检查完成。启动 demo:")
    print("  python -m scripts.run_demo --backend isaac --gui")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
