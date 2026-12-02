"""Opening fault injection; never imports rospy or controls hardware."""
from types import SimpleNamespace

import pytest

from test_tactile import Clock, robot
from release_gripper import release


@pytest.mark.parametrize("mode", ["normal", "short", "no_progress", "failed", "timeout", "send_failed", "arm_fault", "wrong_direction"])
def test_opening_is_bounded_and_always_stopped(mode):
    clock, logs, goals, stops = Clock(), [], [], []
    width = [0.031]
    def snapshot(reference=None):
        if goals and mode == "arm_fault":
            raise RuntimeError("arm fault")
        return robot(clock(), width[0])
    def move(target):
        goals.append(target)
        if mode == "send_failed":
            raise RuntimeError("send failed")
        if mode == "wrong_direction":
            width[0] -= 0.001
        elif mode != "no_progress":
            width[0] = target-(0.0008 if mode == "short" else 0.)
    actions = SimpleNamespace(close_to=move, done=lambda: mode != "timeout",
                              succeeded=lambda: mode != "failed",
                              report=lambda: dict(state=3, result_received=True, success=mode != "failed"),
                              stop=lambda: stops.append(True))
    if mode in ("normal", "short"):
        result = release(SimpleNamespace(snapshot=snapshot), actions, logs.append, clock, clock.sleep)
        assert result["actual_opening_m"] == pytest.approx(0.0042 if mode == "short" else 0.005)
        assert result["contact_release_verified"] is False
    else:
        with pytest.raises(RuntimeError):
            release(SimpleNamespace(snapshot=snapshot), actions, logs.append, clock, clock.sleep)
    assert goals == [pytest.approx(0.036)]
    assert len(stops) == 1
    assert logs[-1] == dict(type="release_stop", success=True)
