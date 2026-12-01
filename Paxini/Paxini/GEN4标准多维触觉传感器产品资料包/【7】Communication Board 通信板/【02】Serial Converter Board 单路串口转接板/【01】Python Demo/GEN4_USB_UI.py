import serial
import time
import serial.tools.list_ports
from typing import Optional, Dict, List
import logging
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

# Configure logging.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Mapping from sensor model to distributed-force data length, in bytes.
SENSOR_DISTRIBUTED_LENGTH = {
    "DP_S1510_Superior": 180,
    "U_M3323_Superior": 378,
    "MC_M2723_Superior": 429,
    "DP_S1813_Elite": 177,
    "DP_S2015_Elite": 255,
    "IP_S1610_Elite": 165,
    "MC_M2020_Elite": 27,
    "DP_S1813_Core": 258,
    "DP_S2716_Core": 465,
    "DP_S3013_Core": 384,
    "IP_M2015_Core": 300,
    "IP_M2324_Core": 405,
    "CP_M3025_Core": 432,
    "DP_M2826_Omega": 552,
    "DP_L3530_Omega": 609,
    "CP_L5325_Omega": 738,
    "GR_M2824_Gripper": 405,
    "GR_M3525_Gripper": 450
}

class SensorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("传感器数据采集系统")
        self.root.geometry("900x700")
        self.root.resizable(True, True)
        
        self.ser = None  # Serial connection object.
        self.running = False  # Data acquisition state.
        self.init_ui()
        
    def init_ui(self):
        # ===== Configuration area =====
        config_frame = ttk.LabelFrame(self.root, text="设备配置")
        config_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # COM port selection.
        ttk.Label(config_frame, text="COM口:").grid(row=0, column=0, padx=5, pady=5, sticky=tk.W)
        self.com_var = tk.StringVar()
        self.com_combo = ttk.Combobox(config_frame, textvariable=self.com_var, width=10)
        self.com_combo.grid(row=0, column=1, padx=5, pady=5)
        ttk.Button(config_frame, text="刷新", command=self.refresh_com_ports).grid(row=0, column=2, padx=5, pady=5)
        
        # Sensor model selection (updates the data length).
        ttk.Label(config_frame, text="传感器型号:").grid(row=0, column=3, padx=5, pady=5, sticky=tk.W)
        self.sensor_model = tk.StringVar(value="DP_S1813_Elite")
        self.sensor_combo = ttk.Combobox(config_frame, textvariable=self.sensor_model, width=15)
        self.sensor_combo['values'] = list(SENSOR_DISTRIBUTED_LENGTH.keys())
        self.sensor_combo.bind("<<ComboboxSelected>>", self.update_length_by_model)  # Update length after model selection.
        self.sensor_combo.grid(row=0, column=4, padx=5, pady=5)
        
        # Module number selection (updates the device address).
        ttk.Label(config_frame, text="模组号:").grid(row=0, column=5, padx=5, pady=5, sticky=tk.W)
        self.module_id = tk.StringVar(value="00")  # Default module number: 00.
        self.module_combo = ttk.Combobox(config_frame, textvariable=self.module_id, width=5)
        self.module_combo['values'] = ["00", "01", "02", "03", "04", "05", "06", "07"]
        self.module_combo.bind("<<ComboboxSelected>>", self.update_device_addr)  # Update the address after module selection.
        self.module_combo.grid(row=0, column=6, padx=5, pady=5)
        
        # Device address display (read-only; calculated from the module number).
        ttk.Label(config_frame, text="设备地址:").grid(row=0, column=7, padx=5, pady=5, sticky=tk.W)
        self.device_addr_var = tk.StringVar(value="01")  # Module 00 corresponds to device address 01.
        ttk.Label(config_frame, textvariable=self.device_addr_var, width=5).grid(row=0, column=8, padx=5, pady=5)
        
        # Data length settings (manually editable).
        ttk.Label(config_frame, text="分布力数据长度(字节):").grid(row=1, column=0, padx=5, pady=5, sticky=tk.W)
        self.dist_length = tk.StringVar(value=str(SENSOR_DISTRIBUTED_LENGTH["DP_S1813_Elite"]))
        self.dist_entry = ttk.Entry(config_frame, textvariable=self.dist_length, width=10)
        self.dist_entry.grid(row=1, column=1, padx=5, pady=5)
        
        ttk.Label(config_frame, text="合力数据长度(字节):").grid(row=1, column=2, padx=5, pady=5, sticky=tk.W)
        self.result_length = tk.StringVar(value="6")
        ttk.Entry(config_frame, textvariable=self.result_length, width=10).grid(row=1, column=3, padx=5, pady=5)
        
        # Control buttons.
        btn_frame = ttk.Frame(config_frame)
        btn_frame.grid(row=1, column=4, columnspan=5, padx=5, pady=5)
        ttk.Button(btn_frame, text="连接设备", command=self.connect_device).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="断开设备", command=self.disconnect_device).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="传感器标定", command=self.calibrate_sensor).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="开始采集", command=self.start_collection).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="停止采集", command=self.stop_collection).pack(side=tk.LEFT, padx=5)
        
        # ===== Log display area =====
        log_frame = ttk.LabelFrame(self.root, text="数据日志")
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, wrap=tk.WORD, state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Initialize the COM port list and device address.
        self.refresh_com_ports()
        self.update_device_addr()

    def refresh_com_ports(self):
        """Refresh the list of available COM ports."""
        ports = [port.device for port in serial.tools.list_ports.comports()]
        self.com_combo['values'] = ports
        if ports:
            self.com_var.set(ports[0])

    def update_device_addr(self, event=None):
        """Calculate the hexadecimal device address from the module number."""
        try:
            module_dec = int(self.module_id.get(), 16)  # Convert the module number to decimal.
            device_dec = module_dec + 1  # Device address = module number + 1.
            device_hex = f"{device_dec:02X}"  # Format as a two-digit uppercase hexadecimal value.
            self.device_addr_var.set(device_hex)
            self.log(f"模组号{self.module_id.get()} → 设备地址{device_hex}")
        except ValueError:
            self.log("模组号格式错误，无法计算设备地址")

    def update_length_by_model(self, event=None):
        """Update the distributed-force data length for the selected model."""
        model = self.sensor_model.get()
        if model in SENSOR_DISTRIBUTED_LENGTH:
            self.dist_length.set(str(SENSOR_DISTRIBUTED_LENGTH[model]))
            self.log(f"自动更新{model}的分布力数据长度为: {SENSOR_DISTRIBUTED_LENGTH[model]}字节")

    def log(self, message: str):
        """Display a message in the UI log."""
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def connect_device(self):
        """Open the selected serial device."""
        if self.ser and self.ser.is_open:
            self.ser.close()
        
        com_port = self.com_var.get()
        if not com_port:
            messagebox.showerror("错误", "请选择COM口")
            return
        
        try:
            self.ser = serial.Serial(
                port=com_port,
                baudrate=921600,
                bytesize=serial.EIGHTBITS,
                parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE,
                timeout=0.1,                    # Read timeout: 0.1 seconds.
                write_timeout=0.1,              # Write timeout: 0.1 seconds.
                inter_byte_timeout=0.0005,      # Inter-byte timeout: 0.5 milliseconds.
                xonxoff=False,
                rtscts=False
            )
            if self.ser.is_open:
                self.log(f"串口连接成功: {com_port}（波特率921600）")
                logger.info(f"串口连接成功: {com_port}")
        except serial.SerialException as e:
            self.log(f"串口连接失败: {str(e)}")
            logger.error(f"串口连接失败: {str(e)}")
            messagebox.showerror("连接失败", str(e))

    def disconnect_device(self):
        """Stop acquisition and close the active serial connection."""
        self.running = False

        if not self.ser or not self.ser.is_open:
            self.ser = None
            self.log("当前没有已连接设备")
            return

        com_port = self.ser.port
        try:
            self.ser.close()
        except serial.SerialException as e:
            self.log(f"断开设备失败: {str(e)}")
            logger.error(f"断开设备失败: {str(e)}")
            messagebox.showerror("断开失败", str(e))
            return

        self.ser = None
        self.log(f"设备已断开: {com_port}")
        logger.info(f"设备已断开: {com_port}")

    def get_commands(self) -> Dict[str, str]:
        """Build command frames."""
        model = self.sensor_model.get()
        device_addr = self.device_addr_var.get()  # Device address in hexadecimal, for example, "01".
        dist_len = int(self.dist_length.get())  # Distributed-force data length in decimal.
        
        # 1. Distributed-force command frame.
        # Frame format: 55 AA 09 00 [device address] 00 FB 0E 04 00 00 [length low byte] [length high byte]
        len_low = dist_len & 0xFF  # Low byte of the data length.
        len_high = (dist_len >> 8) & 0xFF  # High byte of the data length.
        len_hex = f"{len_low:02X}{len_high:02X}"  # Little-endian order: low byte followed by high byte.
        distributed_frame = f"55 AA 09 00 {device_addr} 00 FB 0E 04 00 00 {len_hex[0:2]} {len_hex[2:4]}"
        
        # 2. Calibration command frame.
        # Frame format: 55 AA 0A 00 [device address] 00 79 03 00 00 00 01 00 01
        calibration_frame = f"55 AA 0A 00 {device_addr} 00 79 03 00 00 00 01 00 01"
        
        # 3. Resultant-force command frame.
        # Frame format: 55 AA 09 00 [device address] 00 FB 52 4E 00 00 06 00
        resultant_frame = f"55 AA 09 00 {device_addr} 00 FB 52 4E 00 00 06 00"
        
        return {
            "calibration": calibration_frame,
            "resultant_force": resultant_frame,
            "distributed_force": distributed_frame
        }

    def calculate_lrc(self, data: bytes) -> int:
        """Calculate the LRC checksum."""
        lrc = 0
        for byte in data:
            lrc = (lrc + byte) & 0xFF
        lrc = ((~lrc) + 1) & 0xFF
        return lrc

    def send_command(self, command_type: str) -> Optional[bytes]:
        """Send a command and return its response."""
        if not self.ser or not self.ser.is_open:
            self.log("未连接设备，请先连接")
            return None
        
        commands = self.get_commands()
        if command_type not in commands:
            self.log(f"未知命令类型: {command_type}")
            return None
        
        # Build a command frame with an LRC checksum.
        frame = commands[command_type].replace(" ", "")  # Remove spaces.
        try:
            frame_bytes = bytes.fromhex(frame)
            lrc = self.calculate_lrc(frame_bytes)
            frame_with_lrc = frame + f"{lrc:02X}"  # Append the LRC.
        except ValueError as e:
            self.log(f"生成命令帧失败: {str(e)}")
            return None
        
        # Send the command and print its device address and data length.
        try:
            data_bytes = bytes.fromhex(frame_with_lrc)
            self.ser.write(data_bytes)
            print(f"发送{command_type}命令（设备地址={self.device_addr_var.get()}）: {frame_with_lrc}")
        except serial.SerialException as e:
            self.log(f"命令发送失败: {str(e)}")
            return None
        
        # Read the response.
        time.sleep(0.01)
        response = b""
        start_time = time.time()
        while time.time() - start_time < 0.2:  # 0.2-second timeout.
            if self.ser.in_waiting > 0:
                response += self.ser.read(self.ser.in_waiting)  # Read all currently available bytes at once.
                # Exit early after reading the expected length for this command type.
                if command_type == "resultant_force" and len(response) >= 14 + 3:
                    break
                if command_type == "distributed_force" and len(response) >= 14 + int(self.dist_length.get()):
                    break
            # Brief delay to avoid busy waiting.
            time.sleep(0.0001)
            
        if response:
            print(f"收到响应（{len(response)}字节）: {response.hex()}")
            return response
        print("未收到响应")
        return None

    def calibrate_sensor(self):
        """Calibrate the sensor."""
        response = self.send_command("calibration")
        if response:
            # Validate the frame header.
            if response[:2].hex() == "aa55":
                self.log(f"{self.sensor_model.get()} 标定成功")
            else:
                self.log("标定响应格式错误")
        else:
            self.log("标定失败")

    def parse_resultant_force(self, data: bytes) -> Optional[Dict]:
        """
        Parse resultant-force data, where Fx, Fy, and Fz are 16-bit integers.

        Fx: -200 ~ +200
        Fy: -200 ~ +200
        Fz: 0 ~ 500
        """
        expect_len = int(self.result_length.get())
        if len(data) != expect_len:
            print(f"合力数据长度错误（预期{expect_len}字节，实际{len(data)}字节）")
            return None

        # Decode signed 16-bit little-endian values in Fx, Fy, Fz order.
        raw_fx = int.from_bytes(data[0:2], byteorder="little", signed=True)
        raw_fy = int.from_bytes(data[2:4], byteorder="little", signed=True)
        raw_fz = int.from_bytes(data[4:6], byteorder="little", signed=True)

        # Convert raw values to physical units.
        force_x = raw_fx * 0.05
        force_y = raw_fy * 0.05
        force_z = raw_fz * 0.05

        return {
            "raw": (raw_fx, raw_fy, raw_fz),
            "parsed": (raw_fx, raw_fy, raw_fz),
            "force_N": (force_x, force_y, force_z)
        }


    def parse_distributed_force(self, data: bytes) -> List[Dict]:
        """Parse distributed-force data."""
        parsed = []
        total_len = int(self.dist_length.get())
        if len(data) < total_len:
            print(f"分布力数据长度不足（预期{total_len}字节，实际{len(data)}字节）")
            total_len = len(data)
        
        group_count = total_len // 3  # Each measurement point occupies three bytes.
        for i in range(group_count):
            byte1 = data[i*3]
            byte2 = data[i*3 + 1]
            byte3 = data[i*3 + 2]
            
            val1 = byte1 if byte1 <= 127 else byte1 - 256
            val2 = byte2 if byte2 <= 127 else byte2 - 256
            val3 = byte3
            
            force_x = val1 * 0.1
            force_y = val2 * 0.1
            force_z = val3 * 0.1
            
            parsed.append({
                "index": i,
                "raw": (byte1, byte2, byte3),
                "parsed": (val1, val2, val3),
                "force_N": (force_x, force_y, force_z)
            })
        return parsed

    def collect_data(self):
        """Collect sensor data continuously."""
        if not self.running or not self.ser or not self.ser.is_open:
            return
        
        # Read resultant-force data.
        result_response = self.send_command("resultant_force")
        if result_response and len(result_response) > 14:
            res_len = int(self.result_length.get())
            result_data = result_response[14:14 + res_len]
            result_parsed = self.parse_resultant_force(result_data)
            if result_parsed:
                fx_raw, fy_raw, fz_raw = result_parsed["raw"]
                fx_par, fy_par, fz_par = result_parsed["parsed"]
                fx_n, fy_n, fz_n = result_parsed["force_N"]

                print("\n===== 合力数据 =====")
                # Raw values are 16-bit integers; use 04X to display two-byte hexadecimal values.
                print(f"合力原始16bit值: Fx=0x{fx_raw:04X}, Fy=0x{fy_raw:04X}, Fz=0x{fz_raw:04X}")
                print(f"合力解析原始码值: X={fx_par}, Y={fy_par}, Z={fz_par}")
                self.log(f"合力数据: X={fx_n:.2f}N, Y={fy_n:.2f}N, Z={fz_n:.2f}N")
                self.log(f"")

        
        # Read distributed-force data.
        dist_response = self.send_command("distributed_force")
        if dist_response and len(dist_response) > 14:
            dist_data = dist_response[14:14 + int(self.dist_length.get())]
            dist_parsed = self.parse_distributed_force(dist_data)
            if dist_parsed:
                print("\n===== 分布力数据 =====")
                print(f"总测点: {len(dist_parsed)}")
                for point in dist_parsed:  
                    print(f"测点{point['index']:02d} | 物理值: X={point['force_N'][0]:.1f}N, Y={point['force_N'][1]:.1f}N, Z={point['force_N'][2]:.1f}N")
                print(f"------------------------------------------")
        
        # Schedule the next acquisition cycle after 10 milliseconds.
        self.root.after(10, self.collect_data)

    def start_collection(self):
        """Start data acquisition."""
        if self.running:
            self.log("已在采集数据中")
            return
        
        if not self.ser or not self.ser.is_open:
            messagebox.showwarning("警告", "请先连接设备")
            return
        
        self.running = True
        self.log("开始数据采集...")
        self.collect_data()

    def stop_collection(self):
        """Stop data acquisition."""
        self.running = False
        self.log("已停止数据采集")

    def on_close(self):
        """Release resources before closing the window."""
        self.running = False
        if self.ser and self.ser.is_open:
            self.ser.close()
        self.root.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = SensorUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()



