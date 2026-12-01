"""
从官方 frankarobotics/franka_description 生成可用 URDF，并挂载 Paxini 指垫。

步骤：
  1. 将 xacro 中 $(find franka_description) 替换为绝对路径（无需 ROS）
  2. 展开 fer + franka_hand → URDF
  3. package:// → 绝对路径
  4. 在 leftfinger / rightfinger 内侧附加 Paxini PX6AX 碰撞/视觉盒
  5. 输出到 assets/franka_panda/generated/

用法:
  python -m scripts.prepare_franka_assets
  python -m scripts.prepare_franka_assets --robot fer --ee franka_hand
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

_PKG_ROOT = Path(__file__).resolve().parents[1]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

OFFICIAL_DIR = _PKG_ROOT / "assets" / "franka_panda" / "official_franka_description"
OUT_DIR = _PKG_ROOT / "assets" / "franka_panda" / "generated"

# Paxini PX6AX GEN4：贴在指尖内侧的矩形垫（米）
# 指尖橡胶块内侧（官方 collision 橡胶 tip 约在 z=0.045）；垫厚沿局部 -Y（朝向夹持中心）
PAXINI_PAD_XML = """
  <!-- ========== Paxini PX6AX GEN4 指尖触觉垫（本仓库扩展） ========== -->
  <joint name="paxini_left_joint" type="fixed">
    <origin xyz="0 -0.002 0.045" rpy="0 0 0"/>
    <parent link="{prefix}leftfinger"/>
    <child link="paxini_left_pad"/>
  </joint>
  <link name="paxini_left_pad">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.008"/>
      <inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.022 0.004 0.036"/></geometry>
      <material name="paxini_blue"><color rgba="0.2 0.45 0.85 1"/></material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.022 0.004 0.036"/></geometry>
    </collision>
  </link>

  <joint name="paxini_right_joint" type="fixed">
    <origin xyz="0 -0.002 0.045" rpy="0 0 0"/>
    <parent link="{prefix}rightfinger"/>
    <child link="paxini_right_pad"/>
  </joint>
  <link name="paxini_right_pad">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="0.008"/>
      <inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/>
    </inertial>
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.022 0.004 0.036"/></geometry>
      <material name="paxini_blue"><color rgba="0.2 0.45 0.85 1"/></material>
    </visual>
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><box size="0.022 0.004 0.036"/></geometry>
    </collision>
  </link>
"""


def _rewrite_find(text: str, abs_pkg: str) -> str:
    """$(find franka_description) → 绝对路径（正斜杠，兼容 xacro）。"""
    abs_pkg = abs_pkg.replace("\\", "/")
    text = text.replace("$(find franka_description)", abs_pkg)
    # 个别文件可能用单引号包住 find
    text = re.sub(
        r"\$\(find\s+franka_description\)",
        abs_pkg,
        text,
    )
    return text


def _copy_tree_with_find_rewrite(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    abs_pkg = str(dst.resolve()).replace("\\", "/")
    for path in dst.rglob("*"):
        if path.suffix.lower() in {".xacro", ".urdf", ".yaml", ".xml"}:
            raw = path.read_text(encoding="utf-8")
            new = _rewrite_find(raw, abs_pkg)
            if new != raw:
                path.write_text(new, encoding="utf-8")


def _detect_prefix(urdf_xml: str) -> str:
    """从 URDF 推断 link 前缀（如 '' 或 'fer_'）。"""
    m = re.search(r'<link\s+name="([^"]*leftfinger)"', urdf_xml)
    if not m:
        raise RuntimeError("URDF 中未找到 leftfinger link，无法挂载 Paxini")
    name = m.group(1)  # 例如 fer_leftfinger
    if not name.endswith("leftfinger"):
        raise RuntimeError(f"意外的 finger link 名: {name}")
    return name[: -len("leftfinger")]


def _attach_paxini(urdf_xml: str) -> str:
    prefix = _detect_prefix(urdf_xml)
    pad = PAXINI_PAD_XML.format(prefix=prefix)
    # 插在 </robot> 之前
    if "</robot>" not in urdf_xml:
        raise RuntimeError("无效 URDF：缺少 </robot>")
    return urdf_xml.replace("</robot>", pad + "\n</robot>")


def _package_to_abs(urdf_xml: str, abs_pkg: str) -> str:
    abs_pkg = abs_pkg.replace("\\", "/")
    return urdf_xml.replace("package://franka_description", abs_pkg)


def generate_urdf(robot: str = "fer", ee: str = "franka_hand", with_sc: bool = False) -> Path:
    if not OFFICIAL_DIR.exists():
        raise FileNotFoundError(
            f"未找到官方模型目录: {OFFICIAL_DIR}\n"
            "请先: git clone https://github.com/frankarobotics/franka_description.git "
            f"{OFFICIAL_DIR}"
        )

    try:
        import xacro
    except ImportError as e:
        raise ImportError("请安装 xacro: pip install xacro") from e

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="franka_xacro_") as tmp:
        tmp_pkg = Path(tmp) / "franka_description"
        print(f"[1/4] 复制并重写 xacro → {tmp_pkg}")
        _copy_tree_with_find_rewrite(OFFICIAL_DIR, tmp_pkg)

        xacro_file = tmp_pkg / "robots" / robot / f"{robot}.urdf.xacro"
        if not xacro_file.exists():
            raise FileNotFoundError(f"缺少 xacro: {xacro_file}")

        mappings = {
            "robot_type": robot,
            "hand": "true" if ee != "none" else "false",
            "ee_id": ee if ee != "none" else "franka_hand",
            "with_sc": "true" if with_sc else "false",
            "no_prefix": "false",
            "description_pkg": "franka_description",
        }
        print(f"[2/4] 展开 xacro: {robot} + {ee}")
        doc = xacro.process_file(str(xacro_file), mappings=mappings)
        urdf_xml = doc.toprettyxml(indent="  ")

        abs_pkg = str(OFFICIAL_DIR.resolve()).replace("\\", "/")
        print("[3/4] package:// → 绝对路径")
        urdf_xml = _package_to_abs(urdf_xml, abs_pkg)

        print("[4/4] 附加 Paxini PX6AX 指垫")
        urdf_xml = _attach_paxini(urdf_xml)

        out_name = f"{robot}_{ee}_with_paxini.urdf" if ee != "none" else f"{robot}_with_paxini.urdf"
        out_path = OUT_DIR / out_name
        # 去掉 XML 声明重复
        if urdf_xml.count("<?xml") > 1:
            parts = urdf_xml.split("<?xml")
            urdf_xml = "<?xml" + parts[-1]
        out_path.write_text(urdf_xml, encoding="utf-8")

        # 写一份相对路径清单，便于 Isaac 转换
        meta = OUT_DIR / "asset_info.txt"
        meta.write_text(
            f"robot={robot}\nee={ee}\nurdf={out_path}\nofficial_root={OFFICIAL_DIR.resolve()}\n",
            encoding="utf-8",
        )
        print(f"[完成] {out_path}")
        return out_path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="准备官方 Franka URDF + Paxini")
    parser.add_argument("--robot", default="fer", help="fer | fr3 | fp3 | ...")
    parser.add_argument("--ee", default="franka_hand")
    parser.add_argument("--with-sc", action="store_true")
    args = parser.parse_args(argv)
    generate_urdf(robot=args.robot, ee=args.ee, with_sc=args.with_sc)


if __name__ == "__main__":
    main()
