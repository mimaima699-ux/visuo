#!/usr/bin/env python3
"""Read-only TCPROS JointState timing diagnostic; no rospy or Docker needed."""
import argparse
import json
from pathlib import Path
import socket
import struct
import time
import xmlrpc.client


def read_exact(stream, count):
    data = bytearray()
    while len(data) < count:
        part = stream.recv(count-len(data))
        if not part:
            raise RuntimeError('ROS状态连接关闭')
        data.extend(part)
    return bytes(data)


def frame(stream):
    count, = struct.unpack('<I', read_exact(stream, 4))
    if count > 1024*1024:
        raise ValueError('ROS帧长度异常')
    return read_exact(stream, count)


def joint_state(data):
    offset = 0
    def integer():
        nonlocal offset
        value, = struct.unpack_from('<I',data,offset)
        offset += 4
        return value
    def string():
        nonlocal offset
        n = integer()
        value = data[offset:offset+n].decode('utf-8')
        offset += n
        return value
    seq, sec, nsec = integer(), integer(), integer()
    string()
    names = [string() for _ in range(integer())]
    n = integer()
    positions = struct.unpack_from('<'+'d'*n, data, offset)
    return dict(sequence=seq, source_stamp_s=sec+nsec/1e9, names=names, positions_m=list(positions))


def observe(seconds=8.):
    topic = '/panda_2/franka_gripper/joint_states'
    socket.setdefaulttimeout(2.)
    master = xmlrpc.client.ServerProxy('http://127.0.0.1:11311')
    code, message, system = master.getSystemState('/visuo_gripper_timing_readonly')
    if code != 1:
        raise RuntimeError(message)
    nodes = next((v for k,v in system[0] if k==topic), [])
    if len(nodes) != 1:
        raise RuntimeError('需要且只能有一个夹爪状态发布节点')
    code, message, uri = master.lookupNode('/visuo_gripper_timing_readonly', nodes[0])
    if code != 1:
        raise RuntimeError(message)
    node = xmlrpc.client.ServerProxy(uri)
    code, message, protocol = node.requestTopic('/visuo_gripper_timing_readonly',topic,[['TCPROS']])
    if code != 1 or protocol[0] != 'TCPROS':
        raise RuntimeError('无法读取夹爪TCPROS状态')
    rows, gaps = [], []
    started = time.monotonic()
    with socket.create_connection((protocol[1],protocol[2]),2) as stream:
        fields = dict(callerid='/visuo_gripper_timing_readonly',topic=topic,
                      type='sensor_msgs/JointState',md5sum='3066dcd76a6cfaef579bd0f34173e9fd',tcp_nodelay='1')
        body = b''.join(struct.pack('<I',len(f'{k}={v}'.encode()))+f'{k}={v}'.encode() for k,v in fields.items())
        stream.sendall(struct.pack('<I',len(body))+body)
        frame(stream)
        while time.monotonic()-started < seconds:
            value = joint_state(frame(stream))
            value.update(received_monotonic_s=time.monotonic(),source_age_s=time.time()-value['source_stamp_s'])
            if rows:
                gaps.append(value['received_monotonic_s']-rows[-1]['received_monotonic_s'])
            rows.append(value)
    return dict(schema='gripper-stream-timing-v1', topic=topic, frames=len(rows),
                duration_s=time.monotonic()-started,max_receive_gap_s=max(gaps,default=None),
                gaps_over_250ms=sum(v>.25 for v in gaps),
                duplicate_source_stamps=sum(a['source_stamp_s']==b['source_stamp_s'] for a,b in zip(rows,rows[1:])),
                max_source_age_s=max((r['source_age_s'] for r in rows),default=None),
                last_width_m=sum(rows[-1]['positions_m']) if rows else None,
                robot_commanded=False, samples=rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=observe()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in report.items() if k!='samples'},ensure_ascii=False,indent=2))
