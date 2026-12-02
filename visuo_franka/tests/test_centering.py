import copy

import numpy as np
import pytest

from test_tactile import packet, robot
from tactile_centering import axis_template, propose


def config():
    return dict(axis_template(), verified=True, arm_id="panda_1",
                toward_module_13_base=[0.,1.,0.], closing_axis_base=[0.,1.,0.],
                reference_O_T_EE=np.eye(4).tolist())


@pytest.mark.parametrize("module,sign", [("13",1), ("17",-1)])
def test_coordinated_geometry_keeps_contacted_pad_stationary(module, sign):
    value, state = packet(force=0.3), robot()
    if module == "17":
        value["detection"]["17"] = copy.deepcopy(value["detection"]["13"])
        value["detection"]["13"]["contact"] = False
    result = propose(value,state,config())
    old_center = np.asarray(state["O_T_EE"])[:3,3]
    old_pad = old_center + np.array([0,sign*state["width_m"]/2,0])
    new_center = np.asarray(result["O_T_EE_goal"])[:3,3]
    new_pad = new_center + np.array([0,sign*result["width_goal_m"]/2,0])
    np.testing.assert_allclose(new_pad,old_pad,atol=1e-12)
    assert result["translation_base_m"][1] == pytest.approx(sign*0.00025)
    assert result["executable"] is False


def test_no_direction_never_fabricates_motion():
    result = propose(packet(force=0.3),robot())
    assert result["status"] == "needs_verified_closing_axis"
    assert "O_T_EE_goal" not in result


@pytest.mark.parametrize("mode,status", [("lost","stop_contact_lost"), ("both","stop_bilateral_contact"), ("overload","stop_overload")])
def test_opposing_contact_or_fault_stops_proposals(mode,status):
    value=packet(force=0.3)
    if mode == "lost": value["detection"]["13"]["contact"]=False
    if mode == "both": value["detection"]["17"]["contact"]=True
    if mode == "overload": value["detection"]["13"]["positive_normal_sum_n"]=7.
    assert propose(value,robot(),config())["status"] == status


@pytest.mark.parametrize("key,value", [("verified",False), ("arm_id","panda_2"),
    ("toward_module_13_base",[1,0,0]), ("closing_axis_base",[0,2,0])])
def test_invalid_or_unverified_direction_rejected(key,value):
    axis=config(); axis[key]=value
    with pytest.raises(ValueError): propose(packet(force=0.3),robot(),axis)


def test_changed_hand_orientation_invalidates_base_axis():
    state=robot(); state["O_T_EE"][:2]=[[0,-1,0,0],[1,0,0,0]]
    with pytest.raises(ValueError,match="姿态已改变"): propose(packet(force=0.3),state,config())
