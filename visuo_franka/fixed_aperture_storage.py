"""Check host/container output access before starting tactile or robot tasks."""
import argparse
import json
import os
from pathlib import Path


def container_probe(directory, uid, gid):
    directory = Path(directory)
    if (os.getuid(), os.getgid()) != (uid, gid):
        raise RuntimeError('ROS执行端必须使用宿主机相同UID/GID')
    probe = directory/'.shared_output_probe'
    probe.mkdir()
    with (probe/'writer.json').open('x') as stream:
        json.dump(dict(uid=os.getuid(), gid=os.getgid()), stream)
    # rospy logging must also be writable when the executor is not root.
    logging_probe = directory/'ros_home'/'.write_probe'
    with logging_probe.open('x') as stream:
        stream.write('ok')
    logging_probe.unlink()


def host_check(directory):
    from tactile_core import atomic_json
    directory = Path(directory)
    probe = directory/'.shared_output_probe'
    written = probe/'writer.json'
    identity = json.loads(written.read_text())
    if (identity != dict(uid=os.getuid(), gid=os.getgid()) or
            probe.stat().st_uid != os.getuid() or written.stat().st_uid != os.getuid()):
        raise RuntimeError('容器与宿主机输出属主不一致，禁止启动运动')
    # The planner uses exactly this create-temp-and-replace operation.
    atomic_json(written, dict(host_atomic_replace=True))
    if json.loads(written.read_text()) != dict(host_atomic_replace=True):
        raise RuntimeError('共享输出原子写入校验失败')
    written.unlink()
    probe.rmdir()
    result = dict(shared_output_verified=True, uid=os.getuid(), gid=os.getgid(),
                  container_write_verified=True, host_atomic_replace_verified=True,
                  ros_home_write_verified=True, hardware_commanded=False)
    atomic_json(directory/'shared_output_check.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('container', 'host'))
    parser.add_argument('directory', type=Path)
    parser.add_argument('uid', type=int, nargs='?')
    parser.add_argument('gid', type=int, nargs='?')
    args = parser.parse_args()
    try:
        if args.mode == 'container':
            if args.uid is None or args.gid is None:
                parser.error('container检查需要宿主机UID/GID')
            container_probe(args.directory, args.uid, args.gid)
        else:
            host_check(args.directory)
            print('宿主机/容器输出权限检查通过；未启动触觉或运动。')
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(4, '共享输出权限检查失败：{}；结果目录：{}\n'.format(exc, args.directory))


if __name__ == '__main__':
    main()
