import numpy as np
import pytest

from active_touch_policy import PressCycle, closing_axis, sensor_decision


def packet():
    return dict(schema='visuo-gen3-live-v1', status='ready', session_id='test', sequence=1, module_ids=[13,17],
        sample_started_monotonic_s=9.8, sample_finished_monotonic_s=10.,
        modules={k:dict(distributed_force_n=[[0.,0.,0.] for _ in range(135)],
                        resultant_force_n=[0.,0.,0.]) for k in ('13','17')},
        detection={k:dict(resultant_delta_n=[0.,0.,0.],positive_normal_delta_n=[0.]*135,
                          positive_normal_sum_n=0.,active_taxel_indices=[],contact=False,signal_n=0.,on_threshold_n=.3)
                   for k in ('13','17')})


def test_axis_uses_flange_not_assumed_ee_axes():
    a=np.pi/3
    flange=np.eye(4);flange[:3,:3]=[[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]
    tool=np.eye(4);tool[:3,:3]=[[1,0,0],[0,0,-1],[0,1,0]];tool[:3,3]=[.01,.02,.1]
    result=closing_axis(dict(O_T_EE=(flange@tool).tolist(),F_T_EE=tool.tolist()))
    expected=np.array([-np.sin(a-np.pi/4),np.cos(a-np.pi/4),0])
    np.testing.assert_allclose(result,expected,atol=1e-12)


def test_resultant_contact_without_taxels_does_not_trigger_sample():
    p=packet();p['detection']['13'].update(contact=True,signal_n=.4,resultant_delta_n=[0,0,.4])
    assert sensor_decision(p,10.05)==('advance',[])


def test_taxel_response_stops_advance_for_sampling():
    p=packet();p['detection']['17']['active_taxel_indices']=[24]
    p['detection']['17']['contact']=True
    p['detection']['17']['positive_normal_delta_n'][24]=.3
    assert sensor_decision(p,10.05)==('sample',['17'])


def test_taxel_below_module_contact_threshold_does_not_trigger_empty_export():
    p=packet();p['detection']['13']['active_taxel_indices']=[7]
    p['detection']['13']['positive_normal_delta_n'][7]=.2
    assert sensor_decision(p,10.05)==('advance',[])


@pytest.mark.parametrize('kind',['resultant','single','sum'])
def test_overload_precedes_sampling(kind):
    p=packet();d=p['detection']['13'];d['active_taxel_indices']=[5]
    if kind=='resultant':d['resultant_delta_n']=[0,0,2]
    elif kind=='single':d['positive_normal_delta_n'][5]=1
    else:d['positive_normal_delta_n']=[.1]*135
    assert sensor_decision(p,10.05)[0]=='overload'


def test_stale_force_blocks_motion():
    with pytest.raises(RuntimeError):sensor_decision(packet(),11.)


def test_short_overload_is_not_lost_after_signal_clears():
    p=packet();p['stop_event']={'reason':'force_limit_module_13'}
    assert sensor_decision(p,10.05)==('overload',[])


def test_invalid_force_blocks_motion():
    p=packet();p['modules']['13']['distributed_force_n'][1][2]=25.5
    with pytest.raises(ValueError):sensor_decision(p,10.05)


def test_both_directions_bounded_and_return_to_start_without_response():
    c=PressCycle(np.eye(4));last=0.;seen=[]
    for _ in range(2500):
        offset,take=c.step(.02,'advance',last)
        assert abs(offset)<=.003+1e-10
        assert abs(offset-last)<=.0005*.02+1e-10
        assert not take
        seen.append(offset);last=offset
        if c.phase=='done':break
    assert c.phase=='done' and c.no_contact==[1,-1]
    assert max(seen)==pytest.approx(.003) and min(seen)==pytest.approx(-.003)
    assert last==0


def test_contact_holds_offset_then_unloads():
    c=PressCycle(np.eye(4));offset=0.
    for _ in range(50):offset,_=c.step(.02,'advance',offset)
    before=offset
    for _ in range(20):
        offset,take=c.step(.02,'sample',offset)
        assert take and offset==before
    for _ in range(200):
        offset,_=c.step(.02,'advance',offset)
        if c.phase=='settle':break
    assert c.phase=='settle' and offset==0


def test_overload_never_automatically_retracts():
    c=PressCycle(np.eye(4));c.distance=.001
    with pytest.raises(RuntimeError):c.step(.02,'overload',.001)
    assert c.distance==.001


@pytest.mark.parametrize('dt',[0,-.1,.2,float('nan')])
def test_bad_loop_period_aborts(dt):
    with pytest.raises(ValueError):PressCycle(np.eye(4)).step(dt,'advance',0.)
