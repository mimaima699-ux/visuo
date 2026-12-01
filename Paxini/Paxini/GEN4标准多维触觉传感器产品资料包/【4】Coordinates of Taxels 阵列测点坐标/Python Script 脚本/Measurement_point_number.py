from OCC.Extend.DataExchange import read_step_file
from OCC.Display.SimpleGui import init_display
from OCC.Core.gp import gp_Pnt, gp_Dir
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere
import pandas as pd
import os

# eye:相机位置，at:看向模型的目标点，up:向上方向向量
eye_x, eye_y, eye_z = 2.530459674172256, 23.93794510200415, 52.74766804893242
at_x, at_y, at_z   = 1.3800588788228163, 23.68208354786844, 2.8137606154355126
up_x, up_y, up_z   = -0.5058874471314072, 0.8625691535625476, 0.0072350644266805375

# ===================== 核心配置（请确认文件路径正确） =====================
# STEP模型文件路径
step_file = r"C:\Users\python\cedian\GEN4\PX6AX-GEN4-CP-L5325-Omega_3D.stp"
# Excel测点坐标文件路径（XLSX格式）
excel_file = r"C:\Users\python\cedian\GEN4\PX6AX-GEN4-CP-L5325-Omega.xlsx"


# ===================== 异常处理 + 核心逻辑 =====================
def main():
    # 检查文件是否存在
    if not os.path.exists(step_file):
        print(f"错误：STEP文件不存在 → {step_file}")
        return
    if not os.path.exists(excel_file):
        print(f"错误：Excel文件不存在 → {excel_file}")
        return

    # 读取STEP模型
    try:
        shape = read_step_file(step_file)
        print("STEP模型读取成功")
    except Exception as e:
        print(f"读取STEP模型失败：{e}")
        return

    # 初始化3D显示
    display, start_display, _, _ = init_display()
    # display.FitAll()  # 自适应所有模型/测点，居中显示
    # display.ZoomFactor(1.3)  # 数值<1 → 视野放大/显示区域变大，值越小视野越广

    # 显示模型
    display.DisplayShape(shape, color="black", transparency=0.7, update=True)

    # 配置参数
    origin = (0.0, 0.0, 0.0)
    bia = (0.0, 0.0, 0.0)
    base_radius = 0.4  # 蓝色球体半径
    origin_radius = 1.0
    point_color = "blue"
    point_transparency = 0.5  # 淡蓝色
    text_offset = base_radius * 1.2  # 序号贴球体表面的偏移量
    scale_factor = 0.01  # 放大倍数控制（值越大文本越大）
    bold_repeats = 8  # 重复绘制次数（确保放大后清晰）

    # 显示原点（绿色球体）
    origin_pnt = gp_Pnt(*origin)
    origin_sphere = BRepPrimAPI_MakeSphere(origin_pnt, origin_radius).Shape()
    display.DisplayShape(origin_sphere, color="green", update=False)

    # 读取Excel文件
    try:
        # 读取Excel，自动适配中文编码（XLSX默认是UTF-8/GBK兼容）
        points_df = pd.read_excel(excel_file)
        # points_df = pd.read_csv(excel_file)
        print(f"Excel文件读取成功，共{len(points_df)}个测点")
        
        # 检查必要的列是否存在
        required_cols = ["X", "Y", "Z"]
        if not all(col in points_df.columns for col in required_cols):
            print(f"错误：Excel文件缺少必要列！需要包含 {required_cols}，当前列：{points_df.columns.tolist()}")
            return
        
        points = points_df[required_cols].values.tolist()
    except Exception as e:
        print(f"读取Excel文件失败：{e}")
        # 若Excel读取失败，尝试兼容CSV
        try:
            points_df = pd.read_csv(excel_file.replace(".XLSX", ".csv"), encoding="gbk")
            points = points_df[required_cols].values.tolist()
            print("备用方案：CSV文件读取成功")
        except:
            return

    # 遍历测点，显示球体和序号（变大+加粗）
    for idx, (x, y, z) in enumerate(points, start=1):
        # 计算偏移后坐标
        adj_x = x + bia[0]
        adj_y = y + bia[1]
        adj_z = z + bia[2]
        
        # 显示蓝色测点球体
        point_pnt = gp_Pnt(adj_x, adj_y, adj_z)
        point_sphere = BRepPrimAPI_MakeSphere(point_pnt, base_radius).Shape()
        display.DisplayShape(point_sphere, color=point_color, transparency=point_transparency, update=False)
        
        # 序号基准位置（沿Y轴偏移）
        base_text_pnt = gp_Pnt(adj_x, adj_y + text_offset, adj_z)
        
        # 扩大偏移范围，模拟文本变大一倍
        offsets = [
            (0, 0, 0),  # 中心
            (scale_factor, 0, 0), (-scale_factor, 0, 0),  # 左右
            (0, scale_factor, 0), (0, -scale_factor, 0),  # 上下
            (scale_factor, scale_factor, 0), (-scale_factor, -scale_factor, 0),  # 对角线
            (scale_factor, -scale_factor, 0), (-scale_factor, scale_factor, 0),
            (scale_factor*0.5, scale_factor*0.5, 0), (-scale_factor*0.5, -scale_factor*0.5, 0)  # 中间偏移
        ][:bold_repeats]  # 控制实际绘制的偏移点数量
        
        # 重复绘制文本，叠加出放大加粗效果
        for dx, dy, dz in offsets:
            text_pnt = gp_Pnt(
                base_text_pnt.X() + dx,
                base_text_pnt.Y() + dy,
                base_text_pnt.Z() + dz
            )
            display.DisplayMessage(text_pnt, str(idx))

    # 调整视图并启动显示
    display.View.SetEye(eye_x, eye_y, eye_z)
    display.View.SetAt(at_x, at_y, at_z)
    display.View.SetUp(up_x, up_y, up_z)

    display.Repaint()
    display.FitAll()
    display.ZoomFactor(1.0)


    print("模型和测点加载完成，显示窗口已启动")
    start_display()

    cam_eye = display.View.Eye()
    cam_at = display.View.At()
    cam_up = display.View.Up()
    print(f"eye_x, eye_y, eye_z = {cam_eye[0]}, {cam_eye[1]}, {cam_eye[2]}")
    print(f"at_x, at_y, at_z   = {cam_at[0]}, {cam_at[1]}, {cam_at[2]}")
    print(f"up_x, up_y, up_z   = {cam_up[0]}, {cam_up[1]}, {cam_up[2]}")

if __name__ == "__main__":
    main()