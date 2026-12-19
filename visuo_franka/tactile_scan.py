#!/usr/bin/env python3
"""Fixed or tactile-adaptive small-site acquisition; default read-only preflight."""
import argparse
import json
from pathlib import Path
import signal
import time

import numpy as np

from close_patch_policy import checked_packet, metrics, checked_pressure_target, pressure_target_config
from close_until_patch import run as close_capture
from gripper_probe import GripperActions, RobotMonitor
from release_gripper import release
from relative_unload import RelativeUnload, relative_unload_config
from return_home import check_realtime_config
from ros_bridge import assert_runtime
from tactile_core import atomic_json, read_tactile
from tactile_scan_arm import transfer
from tactile_scan_policy import execute_sites, require_unloaded, require_site_pose, scan_plan, wait_unloaded
from tactile_small_step import (SmallStepBounds, execute_small_step_sites,
                               request_small_step_decision)
from trajectory import transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tactile', 'robot-state', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--single-site', action='store_true',
                        help='只在当前点闭合采样、张开和检查卸载，不调用机械臂换点')
    parser.add_argument('--adaptive-small-steps', action='store_true',
                        help='纯触觉选点，每步0.5–1mm，距本轮固定原点最多3mm，姿态保持')
    parser.add_argument('--continuous-close', action='store_true',
                        help='全程0.2mm/s闭合，不在每0.25mm后主动停顿；保留力和行程限')
    parser.add_argument('--press-to-force', action='store_true',
                        help='每处加压到单点法向变化1.0停加深，有效点≥0.3及噪声门限；现解码单位')
    parser.add_argument('--bilateral-pressure', action='store_true',
                        help='配合--press-to-force：双侧较弱侧峰值达到1.1才达标；任一侧1.2停加深')
    parser.add_argument('--bilateral-contact', action='store_true',
                        help='同帧双侧有效点停止加深，连续3新帧确认；保留独立力限')
    parser.add_argument('--relative-unload', action='store_true',
                        help='结合实测退离、双侧力回落和稳定窗口判断卸载，允许小幅残余；需--path-clear确认物体固定')
    parser.add_argument('--path-clear', action='store_true',
                        help='现场已确认物体固定及整段换点空间；自主模式为起点周围触面内半径3mm，含张开和全部夹爪/线缆')
    args = parser.parse_args()
    if args.bilateral_pressure and not args.press_to_force:
        parser.error('--bilateral-pressure需要--press-to-force')
    if args.bilateral_contact and args.press_to_force:
        parser.error('--bilateral-contact与--press-to-force不能同时使用')
    if args.adaptive_small_steps and args.single_site:
        parser.error('--adaptive-small-steps与--single-site不能同时使用')
    if args.relative_unload and args.execute and not args.path_clear:
        parser.error('--relative-unload执行需要--path-clear确认物体固定及张开/换位空间')
    adaptive_ready = None
    decisions = args.output.parent/'adaptive'
    if args.adaptive_small_steps:
        adaptive_ready = json.loads((decisions/'ready.json').read_text())
        if (adaptive_ready.get('ready') is not True or
                adaptive_ready.get('geometry_calibrated') is not True or
                adaptive_ready.get('visual_used') is not False or
                adaptive_ready.get('max_segment_m') != .001 or
                adaptive_ready.get('radius_from_origin_m') != .003):
            raise RuntimeError('纯触觉规划进程/已验证几何尚未就绪；未连接动作接口')
    import rospy
    from controller_manager_msgs.srv import ListControllers
    rospy.init_node('visuo_tactile_scan', anonymous=True, disable_signals=True)
    def interrupt(*_):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    assert_runtime(rospy, 'real')
    if rospy.get_param('/panda_2/franka_control/robot_ip') != '172.16.0.3':
        raise RuntimeError('机器人IP不符')
    check_realtime_config(rospy.get_param('/panda_2/franka_control/realtime_config', 'enforce'))
    service = '/panda_2/controller_manager/list_controllers'
    rospy.wait_for_service(service, timeout=5)
    listing = rospy.ServiceProxy(service, ListControllers)
    last_health = [0.]
    def health():
        if rospy.is_shutdown():
            raise RuntimeError('ROS关闭')
        if time.monotonic()-last_health[0] >= .5:
            if any(c.state == 'running' and c.name != 'franka_state_controller' for c in listing().controller):
                raise RuntimeError('其他机械臂控制器正在运行')
            last_health[0] = time.monotonic()
    health()
    monitor = RobotMonitor(rospy, 'panda_2')
    robot = monitor.wait()
    initial_packet = read_tactile(args.tactile)
    session = initial_packet['session_id']
    checked_packet(initial_packet, time.monotonic(), session)
    if args.press_to_force or args.bilateral_contact:
        checked_pressure_target(initial_packet, args.bilateral_pressure, args.bilateral_contact)
    plan = scan_plan(robot, single_site=args.single_site or args.adaptive_small_steps)
    if args.adaptive_small_steps:
        plan.update(mode='adaptive-small-translations', arm_reposition_planned=True,
            max_site_offset_m=.003, max_transfer_m=.001, max_sites=16,
            geometry_calibrated=True, visual_used=False, adaptive_ready=adaptive_ready,
            orientation_change_allowed=False)
    plan.update(execute_requested=args.execute, path_clear_confirmed=args.path_clear,
                tactile_session=session, continuous_close=args.continuous_close,
                relative_unload=relative_unload_config() if args.relative_unload else None,
                pressure_target=pressure_target_config(args.bilateral_pressure, args.bilateral_contact)
                    if args.press_to_force or args.bilateral_contact else None)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output/'plan.json', plan)
    atomic_json(args.robot_state, robot)
    if args.adaptive_small_steps:
        print('纯触觉自主小步：闭合采样 → 张开并确认卸载 → CAD多候选更新 → 按信息增益选择下一方向。', flush=True)
        print('每步0.5或1mm，保持姿态；整轮距固定起点最多3mm，最多16处，无新覆盖或无法辨识时停止。', flush=True)
    elif args.single_site:
        print('单位置诊断：闭合并记录原始触觉 → 总开口张开最多5mm → 静止检查卸载；不调用机械臂换点。', flush=True)
    else:
        print('三位置：原点 → 沿触面横向+1mm → -1mm；基座方向{}。'.format(plan['tangent_base']), flush=True)
        print('每次：闭合采样 → 总开口张开最多5mm → 确认实测张开和三帧卸载 → 微移 → 再次闭合。', flush=True)
    if args.continuous_close:
        print('闭合模式：全程0.2mm/s；取消每0.25mm主动停顿，持续检查触觉和反馈，20mm最低开口不变。', flush=True)
    if args.bilateral_contact:
        print('双侧接触模式：单侧响应继续0.2mm/s慢夹；同帧两侧各有≥max(0.3,噪声门限)有效点即停加深，'
              '连续3新帧确认。不要求两侧1.1；单点1.2、合力2.4、正法向和4.5停加深，'
              '原硬过载/行程/通信保护保留。均为现解码单位，未独立标定N。', flush=True)
    elif args.bilateral_pressure:
        print('双侧加压：min(两侧各自最大测点法向变化)≥1.1才达标；单侧先响应仍慢夹，'
              '任一侧测点≥1.2停止加深、≥1.5硬中止；有效点≥max(0.3,噪声门限)。'
              '均为现解码单位，未独立标定N；原合力及行程限制保留。', flush=True)
    elif args.press_to_force:
        print('加压模式：双侧有响应后仍采样加压，任一测点法向变化≥1.0停加深；'
              '有效点≥max(0.3,噪声门限)。现解码单位尚未独立标定为N。', flush=True)
    if args.relative_unload:
        print('相对卸载：两指实测退离、超过初次空间接触位置、双侧力下降及0.5秒稳定联合判断；'
              '原过载/新鲜度保护保留，不修改原零点。', flush=True)
    if not args.execute:
        print('只读预检完成；未发送运动。此路径没有环境避障，实机前须核对方向和空间。', flush=True)
        return
    if not args.path_clear and not args.single_site:
        raise RuntimeError('尚未确认打印方向上的换点空间；未发送运动。现场核对后使用--path-clear')
    # Residual taxels after a reported release must not become the next site's
    # initial contact evidence. Reuse the same checked unloading criterion.
    require_unloaded(initial_packet, time.monotonic(), session)
    if robot['width_m'] < .0205 or robot['width_m'] > .075:
        raise RuntimeError('起始开口不在20.5–75mm实验范围；未运动')
    actions = GripperActions(rospy, 'panda_2', .0005)
    summary = dict(completed=False, full_object_pose_available=False, mode=plan['mode'],
                   arm_reposition_planned=plan['arm_reposition_planned'])
    coverage = {str(s['index']): {k: set() for k in ('13', '17')} for s in plan['sites']}
    began = time.monotonic()
    sequence = initial_packet['sequence']
    release_guard = None
    with (args.output/'events.jsonl').open('x') as events, (args.output/'contact_observations.jsonl').open('x') as observations:
        def record(kind, **extra):
            events.write(json.dumps(dict(type=kind, timestamp_s=time.time(), **extra), allow_nan=False)+'\n')
            events.flush()
        def packet():
            nonlocal sequence
            if time.monotonic()-began > 600:
                raise RuntimeError('多位置实验600秒到限')
            value = read_tactile(args.tactile, expected_session=session)
            checked_packet(value, time.monotonic(), session)
            if value['sequence'] < sequence:
                raise RuntimeError('触觉序号倒退')
            sequence = value['sequence']
            return value
        def unloaded(value):
            if release_guard is not None:
                release_guard.require(value, time.monotonic())
            else:
                require_unloaded(value, time.monotonic(), session)
        def at_site(site):
            state = monitor.snapshot()
            require_site_pose(state, robot, site)
            return state
        def capture(site):
            nonlocal release_guard
            # The frozen release reference is only for the preceding open-hand
            # transfer. It must not turn residuals into contact or alter safety.
            release_guard = None
            health()
            at_site(site)
            coverage.setdefault(str(site['index']), {k:set() for k in ('13', '17')})
            folder = args.output/'sites'/'{:02d}'.format(site['index'])
            result = close_capture(monitor, actions, args.tactile, folder, args.robot_state,
                                   health=health, continuous=args.continuous_close,
                                   press_to_force=args.press_to_force,
                                   bilateral_pressure=args.bilateral_pressure,
                                   bilateral_contact=args.bilateral_contact)
            # Keep each synchronized observation with its robot/finger pose.
            # Do not collapse the same taxel used at different sites or widths.
            for line in (folder/'events.jsonl').read_text().splitlines():
                event = json.loads(line)
                if event.get('type') != 'press_sample' or not event.get('accepted'):
                    continue
                value, state = event['tactile'], event['robot']
                middle = (value['sample_started_monotonic_s']+value['sample_finished_monotonic_s'])/2
                if any(abs(state[k]-middle) > .15 for k in
                       ('arm_received_monotonic_s', 'gripper_received_monotonic_s')):
                    continue
                for k, m in metrics(value).items():
                    for i in m['active']:
                        coverage[str(site['index'])][k].add(i)
                        observations.write(json.dumps(dict(site_index=site['index'], module_id=int(k),
                            taxel_index=i, tactile_sequence=value['sequence'],
                            normal_delta_n=value['detection'][k]['positive_normal_delta_n'][i],
                            robot=state, sample_started_monotonic_s=value['sample_started_monotonic_s'],
                            sample_finished_monotonic_s=value['sample_finished_monotonic_s']), allow_nan=False)+'\n')
            observations.flush()
            return result
        def unload(site):
            nonlocal release_guard
            health()
            release_start = at_site(site)
            relative = None
            if args.relative_unload:
                folder = args.output/'sites'/'{:02d}'.format(site['index'])
                loading = []
                for line in (folder/'events.jsonl').read_text().splitlines():
                    event = json.loads(line)
                    if 'tactile' in event and 'robot' in event:
                        loading.append((event['tactile'], event['robot']))
                relative = RelativeUnload(loading, release_start, session)
            actions.speed = .001
            class ReleaseMonitor:
                def snapshot(self, reference=None):
                    health()
                    state = monitor.snapshot(reference)
                    if (np.linalg.norm(transform(state['O_T_EE'])[:3,3]-site['position_base_m']) > .0003 or
                            not np.allclose(state['F_T_EE'], robot['F_T_EE'], atol=1e-6)):
                        raise RuntimeError('张开时位姿或工具坐标改变')
                    packet()
                    atomic_json(args.robot_state, state)
                    return state
            result = release(ReleaseMonitor(), actions, lambda row: record('release', site=site, detail=row))
            if result['actual_opening_m'] < .004:
                raise RuntimeError('实测张开不足4mm，禁止换点')
            release_width = result['robot']['width_m']
            released_at = time.monotonic()
            print('实测总开口已增加{:.3f}mm，当前{:.3f}mm；静止等待最多12秒确认卸载。'.format(
                result['actual_opening_m']*1000, release_width*1000), flush=True)
            def guard():
                health()
                state = at_site(site)
                if abs(state['width_m']-release_width) > .00015:
                    raise RuntimeError('卸载检查时开口改变')
                atomic_json(args.robot_state, state)
                return state
            def log_unload(packet, robot, consecutive, diagnostic):
                record('unload_check', site=site, robot=robot, tactile=packet,
                       consecutive=consecutive, diagnostic=diagnostic)
            def progress(good, value):
                text='；'.join('{}:变化{:.2f}，合力变化{}'.format(k,d['signal_n'],
                    [round(v,2) for v in d['resultant_delta_n']]) for k,d in value['detection'].items())
                print('卸载确认{}/3：{}'.format(good,text),flush=True)
            result = wait_unloaded(packet, guard, session, log_unload, released_at,
                                   progress=progress, relative=relative)
            if result['mode'] == 'relative':
                release_guard = relative
                result['reference'] = relative.report_reference()
                print('相对卸载通过：实测退离、双侧力回落及稳定窗口均满足；保留原始零点，换位期间监测新增受力。', flush=True)
            record('unload_confirmed', site=site, detail=result)
        def move(site):
            if args.adaptive_small_steps:
                delta = np.asarray(site['position_base_m'])-transform(robot['O_T_EE'])[:3, 3]
                print('已卸载，按新观测自主换点{}，距固定起点{:.3f}mm。'.format(
                    site['index'], np.linalg.norm(delta)*1000), flush=True)
            else:
                print('已卸载，自动换点至位置{}（相对原点{:+.1f}mm）。'.format(
                    site['index'], site['offset_m']*1000), flush=True)
            return transfer(rospy, monitor, site, robot, args.robot_state, packet, unloaded, record,
                            small_step_bounds=SmallStepBounds() if args.adaptive_small_steps else None)
        def decide(site):
            state = at_site(site)
            width = state['width_m']
            def guard():
                health()
                current = at_site(site)
                if abs(current['width_m']-width) > .00015:
                    raise RuntimeError('规划等待时夹爪开口改变')
                unloaded(packet())
                atomic_json(args.robot_state, current)
            return request_small_step_decision(decisions, site, state, guard)
        try:
            if args.adaptive_small_steps:
                summary.update(execute_small_step_sites(robot, capture, unload, decide, move, record))
            else:
                summary.update(execute_sites(plan, capture, unload, move, record))
                if summary.get('sequence_completed') and not summary.get('completed'):
                    print('流程已结束并张开，但采集目标未全部达到；请查看各处reason、双侧接触确认、'
                          '采样质量及独立力限记录。', flush=True)
        except BaseException as exc:
            summary.update(error=str(exc) or type(exc).__name__, diagnostic=getattr(exc, 'diagnostic', None))
            raise
        finally:
            try:
                actions.stop()
                summary['gripper_stop_confirmed'] = True
            except BaseException as exc:
                summary.update(completed=False, full_object_pose_available=False,
                               gripper_stop_confirmed=False, stop_error=str(exc))
                print('夹爪停止未确认，请使用现场停止装置。', flush=True)
            summary['taxels_by_site'] = {s: {k: sorted(v) for k, v in sides.items()} for s, sides in coverage.items()}
            summary['geometry_calibrated'] = bool(adaptive_ready)
            summary['visual_used'] = False
            atomic_json(args.output/'summary.json', summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            rospy.signal_shutdown('tactile scan finished')


if __name__ == '__main__':
    main()
