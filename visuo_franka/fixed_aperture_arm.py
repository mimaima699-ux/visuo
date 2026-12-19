"""Bounded impedance arm segments with tactile interruption and fixed aperture.

No gripper action client is created. The original global workspace is preserved
throughout the session. Phase boundaries never reset the controller or reference.
"""
import json
import time
import numpy as np

from active_touch_startup import (hold_until_ready, wait_connections,
                                 decode_trip_diagnostic, decode_trip_trace, trip_message)
from close_patch_policy import metrics, checked_packet, force_reason
from fixed_aperture_policy import require_fixed_hand
from gripper_probe import ArmMotionGuard
from tactile_scan_policy import require_unloaded
from hold_handoff import exit_request, verify_exit, wait_report
from static_hold import checked_reference
from translation_qualification import measured_endpoint, DISTANCE_M, TOLERANCE_M
from trajectory import transform, rotation_distance

CONTROLLER = 'tactile_press_controller'
HOLD_CHECK_SECONDS = 3.0


class SegmentTimingError(RuntimeError):
    def __init__(self, diagnostic):
        self.diagnostic = diagnostic
        reason = ('控制循环间隔超过100ms' if diagnostic['reason'] == 'loop_period'
                  else '运动段时间超过15秒')
        super().__init__(reason+'：'+json.dumps(diagnostic, ensure_ascii=False))


def segment(rospy, monitor, destination, origin, read_packet, record, mode,
            release_guard=None, proof=None, clock=time.monotonic, pause=time.sleep,
            windowed_speed_guard=False, translation_check=False, stationary_margin=False,
            continuous_program=None, handoff_check=False):
    from controller_manager_msgs.srv import ListControllers, LoadController, UnloadController, SwitchController
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Int32, Float64MultiArray
    from tf.transformations import quaternion_from_matrix
    continuous = continuous_program is not None
    if continuous and (mode != 'transfer' or translation_check or windowed_speed_guard or
                       stationary_margin or release_guard is not None or proof is not None):
        raise ValueError('连续探索仅允许从标准空载换位开始')
    if mode not in ('transfer', 'probe', 'retreat', 'hold') or (mode == 'retreat' and proof is None):
        raise ValueError('固定开口移动模式或退离证明无效')
    if mode == 'hold' and (destination is not None or release_guard is not None or proof is not None):
        raise ValueError('原位保持检查不接受移动目标或接触后的参考')
    if windowed_speed_guard and mode != 'hold':
        raise ValueError('窗口速度判据只允许独立原位保持检查，不允许试探或换点')
    if handoff_check and not stationary_margin:
        raise ValueError('停机交接检查仅限独立原位补偿检查')
    if stationary_margin and (mode != 'hold' or not windowed_speed_guard or translation_check):
        raise ValueError('新补偿限值只允许独立原位窗口检查')
    if translation_check and (mode != 'transfer' or windowed_speed_guard or release_guard is not None or proof is not None):
        raise ValueError('平移检查只允许空载transfer及原始速度保护')
    speed_mode = 'windowed_hold_check' if windowed_speed_guard else 'instantaneous'
    start_state = monitor.wait(allow_guiding=True)
    start, anchor = transform(start_state['O_T_EE']), transform(origin['O_T_EE'])
    destination = start[:3, 3].copy() if mode == 'hold' else np.asarray(destination, dtype=float)
    if (destination.shape != (3,) or not np.isfinite(destination).all() or
            np.linalg.norm(destination-start[:3, 3]) > .0021 or
            np.linalg.norm(destination-anchor[:3, 3]) > .003+1e-8):
        raise ValueError('目标超过本段2mm或全局起点3mm边界')
    if translation_check:
        line_start = anchor[:3, 3].copy()
        line_vector = anchor[:3, 0]/np.linalg.norm(anchor[:3, 0])*DISTANCE_M
        if (np.linalg.norm(start[:3, 3]-line_start) > TOLERANCE_M or
                np.linalg.norm(destination-line_start-line_vector) > 1e-9):
            raise ValueError('往返起点改变或去程不是沿末端X轴0.5mm')
    base = '/panda_2/controller_manager/'
    listing = rospy.ServiceProxy(base+'list_controllers', ListControllers)
    controllers = listing().controller
    if any(c.state == 'running' and c.name != 'franka_state_controller' for c in controllers):
        raise RuntimeError('已有机械臂控制器运行')
    reference = checked_reference(origin.get('hold_reference', {}))
    loaded_reference = getattr(monitor, 'fixed_hold_reference_id', None)
    if loaded_reference is not None and (stationary_margin or getattr(monitor, 'stationary_margin', False)):
        raise RuntimeError('独立原位检查不得跨段复用控制器')
    if loaded_reference is None:
        if mode == 'retreat':
            raise RuntimeError('不能在已接触的退离阶段建立保持补偿')
        if any(c.name == CONTROLLER for c in controllers):
            if not rospy.ServiceProxy(base+'unload_controller', UnloadController)(CONTROLLER).ok:
                raise RuntimeError('旧的已停止触觉控制器卸载失败；未启动运动')
            controllers = [c for c in controllers if c.name != CONTROLLER]
    elif loaded_reference != reference['reference_id']:
        raise RuntimeError('整轮保持参考改变；不在受压期间重新补偿')
    elif not any(c.name == CONTROLLER for c in controllers):
        raise RuntimeError('本轮保持控制器已消失；不在中途重新建立补偿')
    elif getattr(monitor, 'fixed_speed_guard_mode', 'instantaneous') != speed_mode:
        raise RuntimeError('本轮速度判据改变；不重新加载控制器')
    if not any(c.name == CONTROLLER for c in controllers):
        rospy.set_param('/panda_2/'+CONTROLLER, dict(type='franka_example_controllers/TactilePressController',
            arm_id='panda_2', joint_names=['panda_2_joint{}'.format(i) for i in range(1, 8)],
            static_hold_enabled=True, hold_reference=reference, speed_guard_mode=speed_mode,
            stationary_margin=stationary_margin, handoff_check=handoff_check))
        if not rospy.ServiceProxy(base+'load_controller', LoadController)(CONTROLLER).ok:
            from hold_model_review import explain
            # The whole namespace was replaced above. No previous rejection survives.
            review = rospy.get_param('/panda_2/'+CONTROLLER+'/hold_review', {})
            if review:
                record('hold_rejected_before_start', reference_id=reference['reference_id'], review=review)
                raise RuntimeError('启动前静态补偿被拒绝，'+explain(review))
            raise RuntimeError('阻抗控制器初始化失败，未发送启动指令，请查看本轮driver_tail.log')
        monitor.fixed_hold_reference_id = reference['reference_id']
        monitor.fixed_speed_guard_mode = speed_mode
        monitor.stationary_margin = stationary_margin
    if handoff_check and rospy.get_param('/panda_2/'+CONTROLLER+'/accepted_handoff_check') is not True:
        raise RuntimeError('控制器未确认停机交接检查；未启动')
    if stationary_margin and rospy.get_param('/panda_2/'+CONTROLLER+'/accepted_stationary_margin') is not True:
        raise RuntimeError('控制器未确认独立原位检查限值；未启动')
    if (continuous or windowed_speed_guard or translation_check) and rospy.get_param('/panda_2/'+CONTROLLER+'/accepted_speed_guard_mode') != speed_mode:
        raise RuntimeError('控制器未接受所选速度保护模式；未启用')
    compensation = rospy.get_param('/panda_2/'+CONTROLLER+'/accepted_hold_wrench_base')
    wrench = np.asarray(compensation, dtype=float)
    if (wrench.shape != (6,) or not np.isfinite(wrench).all() or
            np.linalg.norm(wrench[:3]) > (2.3 if stationary_margin else 2.) or np.linalg.norm(wrench[3:]) > .5):
        raise RuntimeError('控制器保持补偿无效；未启用运动')
    record('static_hold_compensation', reference_id=reference['reference_id'],
           wrench_base=compensation,
           gravity_nm=rospy.get_param('/panda_2/'+CONTROLLER+'/hold_reference_gravity_nm'))
    status = dict(value=None, received=0., diagnostic=None, trace_values=None)
    def callback(msg):
        status.update(value=msg.data, received=clock())
    subscriber = rospy.Subscriber('/panda_2/'+CONTROLLER+'/trip', Int32, callback, queue_size=1)
    def diagnostic_callback(msg):
        try:
            detail = decode_trip_diagnostic(msg.data)
        except (ValueError, TypeError, OverflowError):
            detail = dict(parse_error='实时诊断格式无效')
        status.update(diagnostic=detail, observation=(detail, clock()))
    diagnostic_subscriber = rospy.Subscriber('/panda_2/'+CONTROLLER+'/trip_diagnostic',
                                             Float64MultiArray, diagnostic_callback, queue_size=1)
    def trace_callback(msg):
        # Parse/write the frozen history after requesting the controller stop.
        status['trace_values'] = msg.data
    trace_subscriber = rospy.Subscriber('/panda_2/'+CONTROLLER+'/trip_trace',
                                        Float64MultiArray, trace_callback, queue_size=1)
    publisher = rospy.Publisher('/panda_2/'+CONTROLLER+'/equilibrium_pose', PoseStamped,
                                queue_size=1, tcp_nodelay=True)
    quaternion = quaternion_from_matrix(start)
    active_since = last_publish = None
    def check_session():
        if not continuous:
            return
        now = clock()
        if rospy.is_shutdown() or now-active_since >= 55.:
            raise RuntimeError('连续探索已关闭或达到55秒控制预算；不自动重启')
        if last_publish is not None and now-last_publish > .1:
            raise RuntimeError('连续探索控制指令间隔超过100ms')
        if status['value'] != 0 or not 0 <= now-status['received'] <= .1:
            raise RuntimeError('实时保护：'+trip_message(status['value'], status['diagnostic']))
    def publish(position):
        nonlocal last_publish
        if continuous and (not np.isfinite(position).all() or
                any(np.linalg.norm(position-pose[:3, 3]) > .003+1e-8 for pose in (start, anchor))):
            raise RuntimeError('连续探索目标超出固定起点包络')
        last_publish = clock()
        msg = PoseStamped(); msg.header.stamp = rospy.Time.now(); msg.header.frame_id = 'panda_2_link0'
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = position.tolist()
        msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w = quaternion.tolist()
        publisher.publish(msg)
    switch = rospy.ServiceProxy(base+'switch_controller', SwitchController)
    attempted = False
    result = dict(completed=False, stop_confirmed=False, contact=False, mode=mode, samples=[],
                  speed_guard_mode=speed_mode, stationary_margin=stationary_margin)
    if handoff_check:
        result['handoff_check'] = True
    failure = None
    session = None
    last_sequence = -1
    phase_start = start
    def guard():
        if hasattr(record, 'check'):
            record.check()
        state = monitor.snapshot(allow_guiding=True)
        arm = monitor.arm.snapshot()
        pose = require_fixed_hand(state, origin)
        if (arm['robot_mode'] not in (1, 2) or
                np.linalg.norm(pose[:3, 3]-anchor[:3, 3]) > .0033 or
                np.linalg.norm(pose[:3, 3]-phase_start[:3, 3]) > .003 or
                rotation_distance(anchor, pose) > .01 or
                abs(state['width_m']-origin['width_m']) > .00015 or
                not np.allclose(state['F_T_EE'], origin['F_T_EE'], atol=1e-6)):
            raise RuntimeError('固定开口探索的模式、开口或实测位姿越界')
        model = state.get('hold_state', {})
        if any(k not in model or not np.allclose(model[k], reference[k], atol=1e-6, rtol=0)
               for k in ('m_ee_kg', 'm_load_kg', 'm_total_kg', 'F_x_Ctotal_m')):
            raise RuntimeError('保持补偿期间机器人负载配置改变或缺失')
        packet = read_packet()
        checked_packet(packet, clock(), session)
        reason = force_reason(packet, soft=True)
        if reason:
            raise RuntimeError('独立力限保护：'+reason)
        if translation_check:
            fraction = float(np.clip(np.dot(pose[:3, 3]-line_start, line_vector)/DISTANCE_M**2, 0, 1))
            if np.linalg.norm(pose[:3, 3]-(line_start+fraction*line_vector)) > TOLERANCE_M:
                raise RuntimeError('平移检查偏离线段超过0.15mm；停止')
        if mode in ('transfer', 'hold'):
            if release_guard is None:
                require_unloaded(packet, clock(), session)
            else:
                release_guard.require(packet, clock())
        return state, packet
    goal = start[:3, 3].copy()

    def run_phase():
        nonlocal last_sequence, goal, destination
        began = previous = clock()
        wait_start = None
        updated_at = began
        release_at = None
        touched_at, settled_at = None, None
        endpoint_stamps = set()
        endpoint_packets = set()
        iteration, last_cycle, last_command_at = 0, None, None
        def check_timing(checked_at, phase):
            period, elapsed = checked_at-previous, checked_at-began
            if period > .1 or elapsed > 15.:
                raise SegmentTimingError(dict(reason='loop_period' if period > .1 else 'segment_duration',
                    mode=mode, phase=phase, loop_period_s=period, max_loop_period_s=.1,
                    segment_elapsed_s=elapsed, max_segment_duration_s=15., iteration=iteration,
                    checked_monotonic_s=checked_at, previous_loop_monotonic_s=previous,
                    last_command_monotonic_s=last_command_at,
                    command_age_s=None if last_command_at is None else checked_at-last_command_at,
                    last_cycle=last_cycle, current_cycle=cycle.copy(),
                    goal_base_m=goal.tolist(), destination_base_m=destination.tolist()))
        while not rospy.is_shutdown():
            now = clock()
            iteration += 1
            cycle = dict(loop_started_monotonic_s=now, loop_period_s=now-previous,
                         segment_elapsed_s=now-began)
            check_session()
            check_timing(now, 'loop_start')
            phase_at = clock()
            state, packet = guard()
            cycle['guard_s'] = clock()-phase_at
            check_timing(clock(), 'after_guard')
            if status['value'] != 0 or not 0 <= clock()-status['received'] <= .1:
                raise RuntimeError('实时保护：'+trip_message(status['value'], status['diagnostic']))
            pose = transform(state['O_T_EE'])
            if mode == 'hold' and np.linalg.norm(pose[:3, 3]-start[:3, 3]) > .00015:
                raise RuntimeError('原位保持检查偏移超过0.15mm；停止，不继续探索')
            if packet['sequence'] < last_sequence:
                raise RuntimeError('固定开口段触觉序号倒退')
            fresh = packet['sequence'] > last_sequence
            phase_at = clock()
            if fresh:
                last_sequence = packet['sequence']
                updated_at = now
                active = any(v['count'] for v in metrics(packet).values())
                if continuous and mode == 'probe' and sum(v['count'] > 0 for v in metrics(packet).values()) > 1:
                    raise RuntimeError('双侧受力，停止试探')
                if mode == 'probe' and active:
                    if touched_at is None:
                        touched_at, goal = now, pose[:3, 3].copy()
                        result['contact'] = True
                    result['samples'].append((packet, state))
                    record('contact_sample', tactile=packet, robot=state)
                elif mode == 'retreat':
                    if release_at is not None:
                        proof.require(packet, now)
                    elif proof.observe(packet, state, now):
                        release_at = now
                        goal = pose[:3, 3].copy()
                        if not continuous:
                            publish(goal)
                            result.update(completed=True, unloaded=True, final_robot=state)
                            break
                record('motion_sample', tactile=packet, robot=state, mode=mode)
            cycle['observe_and_enqueue_s'] = clock()-phase_at
            if now-updated_at > .5:
                raise RuntimeError('固定开口段触觉序号停止更新')
            if touched_at is None and release_at is None and mode != 'hold':
                delta = destination-goal
                step = .0005*(now-previous)
                goal = destination.copy() if np.linalg.norm(delta) <= step else goal+step*delta/np.linalg.norm(delta)
            check_timing(clock(), 'before_publish')
            check_session()
            command_at = clock()
            publish(goal)
            last_command_at = command_at
            cycle['publish_s'] = clock()-command_at
            check_timing(clock(), 'after_publish')
            record('command_sample', mode=mode, command_monotonic_s=command_at,
                   goal_base_m=goal.tolist(), destination_base_m=destination.tolist(),
                   measured_position_base_m=pose[:3, 3].tolist(),
                   robot_received_monotonic_s=state['arm_received_monotonic_s'],
                   tactile_sequence=packet['sequence'],
                   tactile_finished_monotonic_s=packet['sample_finished_monotonic_s'],
                   loop_timing=cycle.copy())
            settled = np.linalg.norm(pose[:3, 3]-goal) < .00015 and np.max(np.abs(state['dq_rad_s'])) < .01
            at_end = np.linalg.norm(goal-destination) < 1e-9
            at_hold = continuous and (release_at is not None or touched_at is not None)
            settled_at = (now if settled_at is None else settled_at) if settled and (at_end or at_hold) else None
            if translation_check or continuous:
                if settled_at is None:
                    endpoint_stamps.clear()
                    endpoint_packets.clear()
                else:
                    if state['arm_received_monotonic_s'] >= settled_at:
                        endpoint_stamps.add(state['arm_received_monotonic_s'])
                    if fresh and packet['sample_started_monotonic_s'] >= settled_at:
                        endpoint_packets.add(packet['sequence'])
            verified = (settled_at is not None and now-settled_at >= .3 and
                        len(endpoint_stamps) >= 3 and len(endpoint_packets) >= 3)
            if release_at is not None and verified:
                result.update(completed=True, unloaded=True, final_robot=state)
                break
            if mode == 'probe' and touched_at is not None and now-touched_at >= .7:
                if continuous and not verified:
                    raise RuntimeError('触碰保持未稳定或反馈不足，不继续移动')
                result.update(completed=True, final_robot=state)
                break
            if mode == 'hold' and now-began >= HOLD_CHECK_SECONDS:
                if handoff_check:
                    checked = clock()
                    observation = status.get('observation')
                    if wait_start is None and observation and 'handoff_rejections' in observation[0]:
                        wait_start = observation[0]
                    if checked-began >= 3.5 or checked-active_since >= 3.75:
                        result['handoff_timeout'] = wait_report(observation, checked, active_since, wait_start)
                        raise RuntimeError('原位交接在限定时间内未连续稳定80ms或缺少新鲜证据，停止且不重试')
                    request = exit_request(observation, checked, active_since)
                    if request is not None and status['value'] == 0:
                        result['handoff_request'] = request
                if not handoff_check or 'handoff_request' in result:
                    result.update(completed=True, final_robot=state, hold_duration_s=now-began,
                                  fixed_target_base_m=destination.tolist())
                    break
            if mode not in ('retreat', 'hold') and touched_at is None and settled_at is not None and now-settled_at >= .3:
                if continuous and not verified:
                    raise RuntimeError('连续探索端点缺少新鲜静止反馈')
                if translation_check:
                    if len(endpoint_stamps) < 3 or len(endpoint_packets) < 3:
                        raise RuntimeError('往返端点缺少三帧新鲜空载触觉或实测位置；停止')
                    outward = 'outward_robot' not in result
                    measured = measured_endpoint(state, origin, destination, outward)
                    record('active_endpoint', name='outward' if outward else 'return', robot=state, **measured)
                    if outward:
                        result['outward_robot'] = state
                        destination = line_start.copy()
                        settled_at = None
                        endpoint_stamps.clear()
                        endpoint_packets.clear()
                        previous = now
                        pause(max(0., .02-(clock()-now)))
                        continue
                result.update(completed=True, final_robot=state)
                break
            previous = now
            cycle['work_s'] = clock()-now
            last_cycle = cycle
            pause(max(0., .02-cycle['work_s']))
        if not result['completed']:
            raise RuntimeError('固定开口探索被ROS关闭中断')

    def drive(target, index, next_mode, released, unloading):
        nonlocal result, mode, release_guard, proof, destination, phase_start
        check_session()
        if next_mode not in ('transfer', 'probe', 'retreat') or (next_mode == 'retreat') != (unloading is not None):
            raise RuntimeError('连续探索阶段或退离证明无效')
        mode, release_guard, proof = next_mode, released, unloading
        result = dict(completed=False, stop_confirmed=False, contact=False, mode=mode,
                      episode=index, samples=[], speed_guard_mode=speed_mode, stationary_margin=False)
        if mode == 'probe' and clock()-active_since >= 39.:
            raise RuntimeError('连续控制剩余时间不足以试探并退离')
        state, packet = guard()
        if next_mode == 'probe':
            if released is None:
                require_unloaded(packet, clock(), session)
            else:
                released.require(packet, clock())
        phase_start = transform(state['O_T_EE'])
        destination = np.asarray(target, dtype=float)
        if (destination.shape != (3,) or not np.isfinite(destination).all() or
                np.linalg.norm(destination-phase_start[:3, 3]) > .0021 or
                np.linalg.norm(destination-anchor[:3, 3]) > .003+1e-8 or
                np.linalg.norm(phase_start[:3, 3]-goal) > .00015):
            raise RuntimeError('阶段起点未稳定或连续探索目标越界')
        record('phase_start', index=index, mode=mode, destination_base_m=destination.tolist())
        run_phase()
        check_session()
        result['phase_settled'] = True
        record('phase_end', index=index, mode=mode, robot=result['final_robot'],
               unloaded=result.get('unloaded', False), contact=result['contact'])
        return result.copy()

    def planning_tick(released):
        # Hold the *same* equilibrium while the host computes. Never follow drift.
        nonlocal mode, release_guard
        mode, release_guard = 'transfer', released
        check_session()
        state, packet = guard()
        if np.linalg.norm(transform(state['O_T_EE'])[:3, 3]-goal) > .00015:
            raise RuntimeError('等待规划时偏离固定保持目标')
        check_session()
        publish(goal)
        record('planning_hold', robot=state, tactile_sequence=packet['sequence'],
               goal_base_m=goal.tolist())
        return state

    try:
        packet_at_start = read_packet()
        session = packet_at_start['session_id']
        if reference['session_id'] != session:
            raise RuntimeError('保持参考与当前触觉会话不同')
        checked_packet(packet_at_start, clock(), session)
        if mode != 'retreat':
            if release_guard is None:
                require_unloaded(packet_at_start, clock(), session)
            else:
                release_guard.require(packet_at_start, clock())
        wait_connections(lambda: (publisher.get_num_connections()>0 and subscriber.get_num_connections()>0 and
                         diagnostic_subscriber.get_num_connections()>0 and trace_subscriber.get_num_connections()>0),
                         rospy.is_shutdown, clock=clock, pause=pause)
        guard()
        if any(c.state == 'running' and c.name != 'franka_state_controller' for c in listing().controller):
            raise RuntimeError('启动前出现其他机械臂控制器')
        active_since = clock()
        attempted = True
        if not switch(start_controllers=[CONTROLLER], stop_controllers=[], strictness=2,
                      start_asap=True, timeout=3.).ok:
            raise RuntimeError('固定开口探索阻抗控制器启动失败')
        def bootstrap_guard():
            state, _ = guard()
            record('startup_state', robot=state)
            if np.linalg.norm(transform(state['O_T_EE'])[:3, 3]-start[:3, 3]) > .0003:
                raise RuntimeError('启动握手期间起点改变')
        hold_until_ready(lambda: publish(start[:3, 3]), lambda:(status['value'], status['received']),
                         bootstrap_guard, rospy.is_shutdown, clock=clock, pause=pause,
                         diagnostic=lambda:status['diagnostic'])
        if not continuous:
            run_phase()
        else:
            check_session()
            outcome = continuous_program(drive, planning_tick)
            check_session()
            result.update(completed=True, exploration=outcome, continuous_controller=True)
    except BaseException as exc:
        failure = exc
        result['completed'] = False
        result['error'] = str(exc) or type(exc).__name__
        if isinstance(exc, SegmentTimingError):
            result['loop_diagnostic'] = exc.diagnostic
        # The finally block updates this same result after the stop request.
        exc.segment_result = result
        raise
    finally:
        try:
            result['start_attempted'] = attempted
            if attempted:
                try:
                    result['stop_requested_monotonic_s'] = clock()
                    result['stop_confirmed'] = bool(switch(start_controllers=[], stop_controllers=[CONTROLLER],
                        strictness=2, start_asap=True, timeout=2.).ok)
                except BaseException as exc:
                    result.update(completed=False, error='停止服务异常，未确认停机：'+str(exc))
                    exc.segment_result = result
                    raise
                if not result['stop_confirmed']:
                    result.update(completed=False, error='阻抗控制器停止未确认')
                    stop_error = RuntimeError('阻抗控制器停止未确认')
                    stop_error.segment_result = result
                    raise stop_error
        finally:
            if result['stop_confirmed']:
                try:
                    result['stopped_robot'] = monitor.snapshot(allow_guiding=True)
                    result['stop_checked_monotonic_s'] = clock()
                except (ValueError, RuntimeError) as exc:
                    result['stop_state_error'] = str(exc)
            # Status and diagnostics are separate ROS messages. Stop first,
            # then allow the matching latched detail to arrive before detaching.
            if handoff_check and result['stop_confirmed'] and status['value'] == 0:
                deadline = clock()+.1
                prior = terminal = None
                while clock() < deadline:
                    data = status['trace_values']
                    if data is not None and data is not prior:
                        prior = data
                        try:
                            terminal = decode_trip_trace(data, allow_normal_stop=True)
                        except (TypeError, ValueError, OverflowError):
                            terminal = None  # A startup reset may have sent an empty trace.
                    diag = status['diagnostic'] or {}
                    if (terminal and terminal['controller_start_monotonic_s'] ==
                            diag.get('controller_start_monotonic_s') and
                            terminal['samples'][-1][0] == diag.get('update_count')):
                        break
                    pause(.005)
            elif result['stop_confirmed'] and status['value'] not in (None, 0):
                deadline = clock()+.1
                while (not status['diagnostic'] or
                       status['diagnostic'].get('trip_code') != status['value'] or
                       (status['diagnostic'].get('schema') in ('tactile-rt-trip-v2','tactile-rt-trip-v3','tactile-rt-trip-v4','tactile-rt-trip-v5') and
                        status['trace_values'] is None)):
                    if clock() >= deadline:
                        break
                    pause(.005)
            if status['diagnostic'] is not None:
                result['trip_diagnostic'] = status['diagnostic']
            result['controller_trip_code'] = status['value']
            if status['trace_values'] is not None:
                try:
                    trace = decode_trip_trace(status['trace_values'], allow_normal_stop=handoff_check)
                    diagnostic = status['diagnostic'] or {}
                    if (trace['trip_code'] != status['value'] or
                            trace['controller_start_monotonic_s'] != diagnostic.get('controller_start_monotonic_s') or
                            trace['samples'][-1][0] != diagnostic.get('update_count')):
                        raise ValueError('实时历史记录与本次保护不匹配')
                    result['rt_trace_received'] = True
                    result_trace = trace
                    if handoff_check and trace['trip_code'] == 0 and 'handoff_request' in result:
                        result['handoff'] = verify_exit(trace, result['handoff_request'], diagnostic)
                except (ValueError, TypeError, OverflowError, KeyError) as exc:
                    result['rt_trace_error'] = str(exc)
                    if handoff_check:
                        data = status['trace_values']
                        result['rt_trace_shape'] = dict(length=len(data), header=[str(v) for v in data[:5]])
            elif handoff_check or status['value'] not in (None, 0):
                result['rt_trace_received'] = False
            try:
                if status['diagnostic'] is not None:
                    record('controller_trip_diagnostic', diagnostic=status['diagnostic'])
                if result.get('rt_trace_received'):
                    record('controller_handoff_trace' if result_trace['trip_code'] == 0
                           else 'controller_trip_trace', trace=result_trace)
                record('segment_result', result={k:v for k,v in result.items() if k != 'samples'})
            except RuntimeError as exc:
                if failure is None:
                    result.update(completed=False, error=str(exc) or type(exc).__name__)
                    exc.segment_result = result
                    raise
                failure.recording_error = str(exc)
            finally:
                trace_subscriber.unregister(); diagnostic_subscriber.unregister(); subscriber.unregister(); publisher.unregister()
    if continuous and result.get('controller_trip_code') != 0:
        exc = RuntimeError('连续探索结束时保护状态异常')
        result.update(completed=False, error=str(exc))
        exc.segment_result = result
        raise exc
    monitor.motion_guard = ArmMotionGuard()
    if continuous:
        try:
            settled_state = monitor.wait()
            if (settled_state['arm_received_monotonic_s'] <= result['stop_checked_monotonic_s'] or
                    not result.get('phase_settled') or 'final_robot' not in result):
                raise RuntimeError('连续探索停止后缺少新鲜反馈或末段稳定证据')
            last = transform(result['final_robot']['O_T_EE'])[:3, 3]
            offset = float(np.linalg.norm(require_fixed_hand(settled_state, origin)[:3, 3]-last))
            result.update(settled_robot=settled_state, post_stop_shift_m=offset)
            if offset > TOLERANCE_M:
                raise RuntimeError('连续探索停止后偏移{:.3f}mm，超过0.15mm'.format(offset*1000))
            packet = read_packet()
            if release_guard is None:
                require_unloaded(packet, clock(), session)
            else:
                release_guard.require(packet, clock())
        except BaseException as exc:
            result.update(completed=False, error=str(exc) or type(exc).__name__)
            exc.segment_result = result
            raise
    elif translation_check:
        try:
            settled_state = monitor.wait()
            if not settled_state['arm_received_monotonic_s'] > result['stop_checked_monotonic_s']:
                raise RuntimeError('没有收到停止后的新鲜位置反馈')
            require_unloaded(read_packet(), clock(), session)
            result['settled_robot'] = settled_state
        except BaseException as exc:
            result.update(completed=False, error=str(exc) or type(exc).__name__)
            exc.segment_result = result
            raise
    else:
        monitor.wait()
    return result
