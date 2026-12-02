import copy

import numpy as np
import pytest

from test_tactile import robot, Clock
from record_centering_axis import axis_candidate, stable_snapshot
from types import SimpleNamespace


def endpoints():
    states = [robot() for _ in range(3)]
    for i, s in enumerate(states):
        s["O_T_EE"][1][3] = i*0.005
    return states


def test_two_translations_produce_unverified_empirical_axis():
    result = axis_candidate(endpoints())
    np.testing.assert_allclose(result["toward_module_13_base"], [0,1,0])
    assert result["verified"] is result["executable"] is False
    assert result["distances_m"] == pytest.approx([0.005,0.005])


@pytest.mark.parametrize("fault", ["reversed", "tiny", "far", "turned", "width", "tool", "arm"])
def test_bad_manual_demonstrations_rejected(fault):
    states = endpoints()
    if fault == "reversed": states[2]["O_T_EE"][1][3] = 0.
    if fault == "tiny": states[1]["O_T_EE"][1][3] = 0.0001
    if fault == "far": states[2]["O_T_EE"][1][3] = 0.03
    if fault == "turned": states[2]["O_T_EE"][:2] = [[0,-1,0,0],[1,0,0,0]]
    if fault == "width": states[2]["width_m"] += 0.001
    if fault == "tool": states[2]["F_T_EE"][0][3] = 0.01
    if fault == "arm": states[2]["arm_id"] = "panda_2"
    with pytest.raises(ValueError): axis_candidate(states)


def test_stable_endpoint_needs_new_feedback():
    clock = Clock()
    fixed = robot(clock())
    with pytest.raises(RuntimeError):
        stable_snapshot(SimpleNamespace(snapshot=lambda **kw: fixed),clock,clock.sleep)


def test_stable_endpoint_accepts_stationary_fresh_frames():
    clock = Clock()
    result = stable_snapshot(SimpleNamespace(snapshot=lambda **kw: robot(clock())),clock,clock.sleep)
    assert result["arm_received_monotonic_s"] >= 100.45
