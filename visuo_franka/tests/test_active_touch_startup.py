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
