import copy
import json
from pathlib import Path

import numpy as np
import pytest

from measured_mount import build_measured_mount, inspect_measured_mount
from adaptive_small_step_worker import small_step_geometry_gaps
from visuo.kinematics import URDFKinematics


def inputs():
    from tactile_pose import geometry_template
    template = geometry_template()
    # Synthetic array and casing dimensions; use the shipped FER finger frames.
    for module in template['modules'].values():
        module['taxel_positions_m'] = [[x*.001, y*.001, .004]
                                       for x in range(-4, 5) for y in range(15)]
    measurements = dict(paired_robot_width_m=.07525, confirmed_by_user=dict(
        soft_face_gap_m=.075, reported_connection_plane_to_body_bottom_m=.072,
        body_bottom_to_square_edge_m={'13': .064, '17': .064},
        same_fingers_mirror_installed=True, equal_adhesive_spacer_thickness=True))
    boundary = dict(square_edge_y_m=-.003, surface_z_m=.004, surface_centre_x_m=.001)
    names = ('flange_plane_confirmed', 'no_extra_adapter_confirmed', 'module_to_hand_side_verified',
             'longitudinal_axes_verified', 'transverse_axes_verified', 'vendor_serial_order_supported',
             'vendor_metric_units_supported', 'casing_square_edge_identified')
    evidence = dict.fromkeys(names, True)
    evidence.update(hand_link='fer_hand', taxel_order_evidence='test source', modules={
        '13': dict(hand_side=1, actual_module_id=5, link='fer_leftfinger'),
        '17': dict(hand_side=-1, actual_module_id=9, link='fer_rightfinger')})
    kin = URDFKinematics(Path(template['urdf']), template['flange_link'])
    return template, measurements, boundary, evidence, kin


def test_actual_urdf_right_finger_rotation_and_physical_gap():
    t, m, b, e, k = inputs()
    g = build_measured_mount(t, m, b, e, k)
    report = inspect_measured_mount(g, m, b, k, m['paired_robot_width_m'])
    assert report['predicted_soft_gap_m'] == pytest.approx(.075)
    assert report['square_edge_heights_hand_m'] == pytest.approx({'13': .136, '17': .136})
    assert report['inward_normals_hand']['13'] == pytest.approx([0., -1., 0.])
    assert report['inward_normals_hand']['17'] == pytest.approx([0., 1., 0.])
    assert report['rotation_determinants'] == pytest.approx({'13': 1., '17': 1.})
    # FER's mirrored finger frames require the SAME local mounting rotation.
    assert np.allclose(np.asarray(g['modules']['13']['link_from_sensor'])[:3, :3],
                       np.asarray(g['modules']['17']['link_from_sensor'])[:3, :3])


def test_current_width_does_not_repair_with_historical_gap():
    t, m, b, e, k = inputs();g = build_measured_mount(t, m, b, e, k)
    current = inspect_measured_mount(g, m, b, k, .070)
    assert current['predicted_soft_gap_m'] == pytest.approx(.06975)
    assert current['gap_is_new_measurement'] is False


def test_casing_edge_is_not_implicitly_a_taxel_extremum():
    t, m, b, e, k = inputs();g = build_measured_mount(t, m, b, e, k)
    # The deliberately different casing reference must still land at A+H.
    assert b['square_edge_y_m'] != np.asarray(t['modules']['13']['taxel_positions_m'])[:, 1].min()
    assert inspect_measured_mount(g, m, b, k, .05)['square_edge_heights_hand_m']['13'] == pytest.approx(.136)


@pytest.mark.parametrize('missing', ['flange_plane_confirmed', 'transverse_axes_verified', 'vendor_serial_order_supported'])
def test_missing_evidence_keeps_geometry_blocked(tmp_path, missing):
    t, m, b, e, k = inputs();e[missing] = False;g = build_measured_mount(t, m, b, e, k)
    assert g['calibrated'] is False
    p = tmp_path/'candidate.json';p.write_text(json.dumps(g))
    assert small_step_geometry_gaps(p)


def test_no_input_geometry_mutation_or_serial_mirroring():
    t, m, b, e, k = inputs();before = copy.deepcopy(t);g = build_measured_mount(t, m, b, e, k)
    assert t == before
    assert g['modules']['17']['taxel_positions_m'] == t['modules']['17']['taxel_positions_m']


def test_no_nonrigid_or_unconfirmed_unequal_spacers():
    t, m, b, e, k = inputs();m['confirmed_by_user']['equal_adhesive_spacer_thickness'] = False
    with pytest.raises(ValueError, match='胶层相同'):
        build_measured_mount(t, m, b, e, k)
