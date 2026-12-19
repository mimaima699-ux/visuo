import pytest

from active_touch_startup import hold_until_ready, wait_connections


class Clock:
    def __init__(self):
        self.now = 0.
    def time(self):
        return self.now
    def pause(self, dt):
        self.now += dt


def test_transport_connects_before_enabling_controller():
    c = Clock()
    wait_connections(lambda: c.now >= .3, lambda: False, clock=c.time, pause=c.pause)
    assert .3 <= c.now < .32


def test_transport_timeout_does_not_enable_control():
    c = Clock()
    with pytest.raises(RuntimeError, match='未启用'):
        wait_connections(lambda: False, lambda: False, timeout=.1, clock=c.time, pause=c.pause)


def test_delayed_feedback_keeps_anchor_heartbeat_until_ready():
    c = Clock(); sent = []
    def status():
        return (0, c.now) if c.now >= .4 else (None, 0.)
    hold_until_ready(lambda: sent.append(c.now), status, lambda: None, lambda: False,
                     clock=c.time, pause=c.pause)
    assert c.now >= .4 and len(sent) >= 20
    assert max(b-a for a,b in zip(sent, sent[1:])) < .03


def test_trip_immediately_aborts_without_new_anchor_command():
    c = Clock(); sent = []
    with pytest.raises(RuntimeError, match='保护 6'):
        hold_until_ready(lambda: sent.append(1), lambda: (6, c.now), lambda: None,
                         lambda: False, clock=c.time, pause=c.pause)
    assert sent == [] and c.now == 0


def test_stale_zero_status_never_arms():
    c = Clock()
    with pytest.raises(RuntimeError, match='状态超时'):
        hold_until_ready(lambda: None, lambda: (0, -1.), lambda: None,
                         lambda: False, timeout=.2, clock=c.time, pause=c.pause)


def test_tactile_guard_aborts_startup_before_publishing():
    c = Clock(); sent = []
    def guard():
        raise RuntimeError('触觉超限')
    with pytest.raises(RuntimeError, match='触觉超限'):
        hold_until_ready(lambda: sent.append(1), lambda: (0, c.now), guard,
                         lambda: False, clock=c.time, pause=c.pause)
    assert sent == []


def test_numeric_trip_diagnostic_retains_invalid_period_without_invalid_json():
    import json
    from active_touch_startup import decode_trip_diagnostic, trip_message
    detail = decode_trip_diagnostic([1,6,1,float('nan'),2,.01,0,255,2])
    assert detail['period_s'] == 'nan'
    assert detail['numeric_fault_code'] == 1
    json.dumps(detail,allow_nan=False)
    assert '控制周期' in trip_message(6,detail)
    assert '控制周期' not in trip_message(2,detail)


def test_malformed_trip_diagnostic_is_rejected():
    from active_touch_startup import decode_trip_diagnostic
    with pytest.raises(ValueError): decode_trip_diagnostic([0,6,1])


@pytest.mark.parametrize('mask', [1, 2, 3])
def test_speed_diagnostic_distinguishes_joint_and_tcp_with_actual_values(mask):
    from active_touch_startup import decode_trip_diagnostic, trip_message
    diagnostic = decode_trip_diagnostic([2,4,0,.001,22,.02094,0,255,2,.081,.0052,6,mask,100.])
    assert diagnostic['max_joint_speed_rad_s'] == .081
    assert diagnostic['tcp_speed_m_s'] == .0052
    assert diagnostic['fastest_joint'] == 6
    text = trip_message(4, diagnostic)
    assert ('关节6' in text) == bool(mask & 1)
    assert ('末端速度' in text) == bool(mask & 2)
    assert '数值子错误' not in text


def trace_values():
    from active_touch_startup import TRACE_COLUMNS
    width = len(TRACE_COLUMNS)
    values = [0.]*(34+128*width)
    values[:8] = [1,width,2,4,100.,.73,.1,.83]
    for i, count in enumerate([21,22]):
        values[34+i*width:34+i*width+6] = [count,.001,count*.001,4 if i else 0,0,255]
    return values


def test_trace_preserves_trigger_frame_torques_and_nonfinite_values_as_valid_json():
    import json
    from active_touch_startup import TRACE_COLUMNS, decode_trip_trace
    values = trace_values()
    col = TRACE_COLUMNS.index('previous_torque2_nm')
    values[34+len(TRACE_COLUMNS)+col] = 1.234
    values[34+TRACE_COLUMNS.index('target_age_s')] = float('nan')
    trace = decode_trip_trace(values)
    assert trace['sample_count'] == 2 and trace['samples'][-1][0] == 22
    assert trace['samples'][-1][col] == 1.234
    assert trace['model_at_start']['m_load_kg'] == .1
    assert len(trace['samples']) == 2  # Unused capacity cannot become samples.
    json.dumps(trace, allow_nan=False)


@pytest.mark.parametrize('fault', ['width', 'count', 'sequence', 'trigger', 'length'])
def test_trace_rejects_corrupt_or_unrelated_frame_sequences(fault):
    from active_touch_startup import TRACE_COLUMNS, decode_trip_trace
    values = trace_values()
    if fault == 'width': values[1] += 1
    if fault == 'count': values[2] = 129
    if fault == 'sequence': values[34+len(TRACE_COLUMNS)] += 1
    if fault == 'trigger': values[34+len(TRACE_COLUMNS)+3] = 0
    if fault == 'length': values.pop()
    with pytest.raises(ValueError): decode_trip_trace(values)
