"""Startup handshake with an unchanged equilibrium and unchanged RT watchdog."""
import time
import math

TRIP_REASONS = {
    1: '命令心跳或目标无效', 2: '外力/力矩超限', 3: '位移/关节偏移超限',
    4: '速度超限', 5: '姿态超限', 6: '周期或状态数值无效',
    7: '目标位姿超限', 8: '总时间超限',
}

NUMERIC_FAULTS = {
    0: '无数值子错误', 1: '控制周期无效或超过10ms', 2: '关节位置非有限值',
    3: '关节速度非有限值', 4: '外力/力矩非有限值', 5: '末端位置非有限值',
    6: '雅可比非有限值', 7: '科氏力矩非有限值', 8: '末端朝向非有限值',
    9: '上一周期指令力矩非有限值', 10: '计算后的目标力矩非有限值',
}


HANDOFF_REASONS = ('period', 'position', 'joint_speed', 'raw_speed', 'window_warmup',
                   'window_speed', 'torque_gap', 'torque_band')


def decode_trip_diagnostic(values):
    if not ((len(values) == 9 and values[0] == 1) or
            (len(values) == 14 and values[0] == 2) or
            (len(values) == 22 and values[0] == 3) or
            (len(values) == 26 and values[0] == 4) or
            (len(values) == 36 and values[0] == 5)):
        raise ValueError('实时诊断格式无效')
    def number(value):
        return float(value) if math.isfinite(value) else str(value)
    result = dict(schema='tactile-rt-trip-v{}'.format(int(values[0])), trip_code=int(values[1]),
                numeric_fault_code=int(values[2]),
                numeric_fault=NUMERIC_FAULTS.get(int(values[2]), '未知数值子错误'),
                period_s=number(values[3]), update_count=int(values[4]),
                elapsed_s=number(values[5]), first_update=bool(values[6]),
                finite_mask=int(values[7]), robot_mode=int(values[8]))
    if values[0] in (2, 3, 4, 5):
        mask = int(values[12])
        if mask not in range(8 if values[0] >= 3 else 4) or not 1 <= int(values[11]) <= 7:
            raise ValueError('实时速度诊断无效')
        result.update(max_joint_speed_rad_s=number(values[9]), tcp_speed_m_s=number(values[10]),
            fastest_joint=int(values[11]), speed_fault_mask=mask,
            speed_conditions=[name for bit, name in [(1, 'joint'), (2, 'tcp'), (4, 'window_tcp')] if mask & bit],
            joint_speed_limit_rad_s=.08, tcp_speed_limit_m_s=.005,
            controller_start_monotonic_s=number(values[13]))
        if values[0] >= 3:
            if (values[14] != .01 or values[17] != .005 or
                    any(not math.isfinite(v) or v < 0 for v in values[15:22]) or
                    values[20] != int(values[20]) or values[21] not in (0,1)):
                raise ValueError('原位窗口速度诊断无效')
            result.update(speed_guard_mode='windowed_hold_check', tcp_speed_limit_m_s=values[14],
                window_tcp_speed_m_s=values[15],window_span_s=values[16],
                window_tcp_limit_m_s=values[17],peak_raw_tcp_speed_m_s=values[18],
                peak_window_tcp_speed_m_s=values[19],target_paused_updates=int(values[20]),
                window_ready=bool(values[21]))
    if values[0] >= 4:
        if (any(not math.isfinite(v) or v < 0 for v in values[22:]) or
                any(values[i] != int(values[i]) for i in (1, 2, 4, 7, 8, 12, 24)) or
                values[24] > values[4] or values[25] not in (0, 1) or
                (values[25] and (values[1] or values[2] or values[12] or not values[21] or
                                 values[22] < .08 or values[23] > .08))):
            raise ValueError('原位交接诊断无效')
        result.update(handoff_quiet_s=values[22], handoff_band_nm=values[23],
                      raw_above_motion_limit_updates=int(values[24]), handoff_ready=bool(values[25]))
    if values[0] == 5:
        if (values[35] not in range(256) or values[34] < values[22] or
                any(v != int(v) or v > values[4] for v in values[26:34])):
            raise ValueError('原位交接中断统计无效')
        result.update(handoff_rejections=dict(zip(HANDOFF_REASONS, map(int, values[26:34]))),
                      handoff_longest_window_s=values[34],
                      handoff_last_rejection=[name for i,name in enumerate(HANDOFF_REASONS)
                                              if int(values[35]) & (1 << i)])
    return result


TRACE_COLUMNS = (
    ['update_count', 'period_s', 'elapsed_s', 'trip_code', 'numeric_fault_code', 'finite_mask'] +
    ['q{}_rad'.format(i) for i in range(1, 8)] +
    ['dq{}_rad_s'.format(i) for i in range(1, 8)] +
    ['position_{}_m'.format(a) for a in 'xyz'] +
    ['equilibrium_{}_m'.format(a) for a in 'xyz'] +
    ['velocity_{}_{}'.format(a, 'm_s' if i < 3 else 'rad_s')
     for i, a in enumerate(['x', 'y', 'z', 'rx', 'ry', 'rz'])] +
    ['wrench_{}_{}'.format(a, 'n' if i < 3 else 'nm')
     for i, a in enumerate(['x', 'y', 'z', 'rx', 'ry', 'rz'])] +
    [name+'{}_nm'.format(i) for name in ['measured_torque', 'previous_torque',
        'calculated_torque', 'commanded_torque', 'coriolis'] for i in range(1, 8)] +
    ['target_valid', 'target_age_s', 'max_joint_speed_rad_s', 'fastest_joint',
     'tcp_speed_m_s', 'angular_speed_rad_s', 'anchor_displacement_m',
     'anchor_rotation_rad', 'torque_calculated', 'target_offset_m'])


def decode_trip_trace(values, *, allow_normal_stop=False):
    """Decode the frozen 1kHz history; unused ring slots never become observations."""
    header, capacity, width = 34, 128, len(TRACE_COLUMNS)
    if (len(values) != header+capacity*width or values[0] != 1 or values[1] != width or
            values[2] != int(values[2]) or not 1 <= int(values[2]) <= capacity or
            values[3] != int(values[3]) or not (0 if allow_normal_stop else 1) <= int(values[3]) <= 8 or
            not math.isfinite(values[4])):
        raise ValueError('实时历史记录格式无效')
    def number(v): return float(v) if math.isfinite(v) else str(v)
    count = int(values[2])
    rows = [[number(v) for v in values[header+i*width:header+(i+1)*width]] for i in range(count)]
    if (any(not math.isfinite(float(r[0])) or r[0] != int(r[0]) for r in rows) or
            any(b[0] != a[0]+1 for a, b in zip(rows, rows[1:])) or
            rows[-1][3] != values[3]):
        raise ValueError('实时历史记录序列或触发帧无效')
    return dict(schema='tactile-rt-trace-v1', controller_start_monotonic_s=values[4],
        trip_code=int(values[3]), capacity=capacity, sample_count=count,
        columns=TRACE_COLUMNS, samples=rows,
        model_at_start=dict(m_ee_kg=number(values[5]), m_load_kg=number(values[6]),
            m_total_kg=number(values[7]), F_x_Ctotal_m=[number(v) for v in values[8:11]],
            q_anchor_rad=[number(v) for v in values[11:18]],
            position_anchor_m=[number(v) for v in values[18:21]],
            wrench_anchor=[number(v) for v in values[21:27]],
            gravity_nm=[number(v) for v in values[27:34]]))


def trip_message(value, diagnostic=None):
    message = TRIP_REASONS.get(value, '保护状态过期')
    if diagnostic and diagnostic.get('trip_code') == value:
        if value == 6:
            message += '；'+diagnostic['numeric_fault']
        if value == 4 and 'speed_fault_mask' in diagnostic:
            def fmt(v): return '{:.6g}'.format(v) if isinstance(v, (int, float)) else str(v)
            if diagnostic['speed_fault_mask'] & 1:
                message += '；关节{}速度{}rad/s > {}rad/s'.format(diagnostic['fastest_joint'],
                    fmt(diagnostic['max_joint_speed_rad_s']), diagnostic['joint_speed_limit_rad_s'])
            if diagnostic['speed_fault_mask'] & 2:
                message += '；末端速度{}m/s > {}m/s'.format(
                    fmt(diagnostic['tcp_speed_m_s']), diagnostic['tcp_speed_limit_m_s'])
            if diagnostic['speed_fault_mask'] & 4:
                message += '；{}ms窗口位移速度{}m/s > {}m/s'.format(
                    fmt(diagnostic['window_span_s']*1000),fmt(diagnostic['window_tcp_speed_m_s']),
                    diagnostic['window_tcp_limit_m_s'])
        message += '，周期={}s，第{}次更新'.format(diagnostic['period_s'], diagnostic['update_count'])
    return message


def wait_connections(connected, shutdown, timeout=3., clock=time.monotonic, pause=time.sleep):
    deadline = clock()+timeout
    while not connected():
        if shutdown() or clock() >= deadline:
            raise RuntimeError('启动前ROS命令/状态连接超时；未启用试压控制器')
        pause(.01)


def hold_until_ready(publish_anchor, status, guard, shutdown, timeout=2.,
                     clock=time.monotonic, pause=time.sleep, diagnostic=None):
    deadline = clock()+timeout
    while not shutdown():
        guard()
        value, received = status()
        now = clock()
        if value not in (None, 0):
            raise RuntimeError('试压启动保护 {}：{}'.format(value,
                trip_message(value, diagnostic() if diagnostic is not None else None)))
        # Publish only the original equilibrium while waiting for feedback.
        publish_anchor()
        if value == 0 and 0 <= now-received <= .1:
            return
        if now >= deadline:
            raise RuntimeError('试压启动状态超时（未收到新鲜保护反馈）')
        pause(.02)
    raise RuntimeError('ROS关闭，终止试压启动')
