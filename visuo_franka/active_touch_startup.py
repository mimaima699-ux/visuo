"""Startup handshake with an unchanged equilibrium and unchanged RT watchdog."""
import time

TRIP_REASONS = {
    1: '命令心跳或目标无效', 2: '外力/力矩超限', 3: '位移/关节偏移超限',
    4: '速度超限', 5: '姿态超限', 6: '周期或状态数值无效',
    7: '目标位姿超限', 8: '总时间超限',
}


def wait_connections(connected, shutdown, timeout=3., clock=time.monotonic, pause=time.sleep):
    deadline = clock()+timeout
    while not connected():
        if shutdown() or clock() >= deadline:
            raise RuntimeError('启动前ROS命令/状态连接超时；未启用试压控制器')
        pause(.01)


def hold_until_ready(publish_anchor, status, guard, shutdown, timeout=2.,
                     clock=time.monotonic, pause=time.sleep):
    deadline = clock()+timeout
    while not shutdown():
        guard()
        value, received = status()
        now = clock()
        if value not in (None, 0):
            raise RuntimeError('试压启动保护 {}：{}'.format(value, TRIP_REASONS.get(value, '未知保护')))
        # Publish only the original equilibrium while waiting for feedback.
        publish_anchor()
        if value == 0 and 0 <= now-received <= .1:
            return
        if now >= deadline:
            raise RuntimeError('试压启动状态超时（未收到新鲜保护反馈）')
        pause(.02)
    raise RuntimeError('ROS关闭，终止试压启动')
