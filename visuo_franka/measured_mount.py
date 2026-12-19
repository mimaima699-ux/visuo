"""Construct a measured mount in the selected URDF; no hardware access."""
import copy

import numpy as np

from trajectory import transform


def build_measured_mount(template, constraints, boundary, evidence, kinematics):
    """Use casing references and the ORIGINAL paired width/gap measurement.

    Evidence is collected separately from manual presses and source drawings.
    Diagnostic forces never become object contacts or a motion baseline here.
    """
    result = copy.deepcopy(template)
    checks = {
        name: evidence.get(name) is True for name in (
            'flange_plane_confirmed', 'no_extra_adapter_confirmed',
            'module_to_hand_side_verified', 'longitudinal_axes_verified',
            'transverse_axes_verified', 'vendor_serial_order_supported',
            'vendor_metric_units_supported', 'casing_square_edge_identified')}
    measured = constraints['confirmed_by_user']
    width = float(constraints['paired_robot_width_m'])
    gap = float(measured['soft_face_gap_m'])
    body_z = float(measured['reported_connection_plane_to_body_bottom_m'])
    square_y = float(boundary['square_edge_y_m'])
    surface_z = float(boundary['surface_z_m'])
    centre_x = float(boundary['surface_centre_x_m'])
    if (not np.isfinite([width, gap, body_z, square_y, surface_z, centre_x]).all()
            or not 0 < gap <= .09 or not 0 < width <= .085 or not 0 < body_z < .2):
        raise ValueError('安装尺寸/配对开口无效')
    if (measured['same_fingers_mirror_installed'] is not True or
            measured['equal_adhesive_spacer_thickness'] is not True):
        raise ValueError('当前测量法要求两侧居中、镜像且胶层相同')
    names = result['finger_joint_names']
    links = kinematics.forward(dict(zip(names, [0., 0.])))
    hand = transform(links[evidence['hand_link']])
    if (np.linalg.norm(hand[:3, 3]) > 1e-8 or
            not np.allclose(hand[:3, 2], [0., 0., 1.], atol=1e-8)):
        raise ValueError('该URDF的手部原点/轴不对应已确认的法兰安装面')
    points = np.asarray(result['modules']['13']['taxel_positions_m'])
    if points.shape != (135, 3) or not np.isfinite(points).all():
        raise ValueError('需要135个米制厂家测点')
    if not np.array_equal(points, result['modules']['17']['taxel_positions_m']):
        raise ValueError('本轮证据针对两侧相同的厂家布局，不自动镜像或重排点阵')
    offset = (width-gap)/2
    for key, side in [('13', 1), ('17', -1)]:
        binding = evidence['modules'][key]
        if binding['hand_side'] != side:
            raise ValueError('模块到手指正负侧证据不一致')
        extension = float(measured['body_bottom_to_square_edge_m'][key])
        if not np.isfinite(extension) or not 0 < extension < .2:
            raise ValueError('机身底面到方边的测量无效')
        # +Y runs from body to trapezoid; exposed +Z faces the inter-finger gap.
        desired = np.eye(4)
        desired[:3, :3] = [[side, 0., 0.], [0., 0., -side], [0., 1., 0.]]
        desired[:3, 3] = [-side*centre_x, side*(surface_z-offset),
                           body_z+extension-square_y]
        link = binding['link']
        # In particular, the selected FER right finger rotates by pi at origin.
        mounting = transform(np.linalg.inv(transform(links[link])) @ hand @ desired)
        info = result['modules'][key]
        info.update(link=link, link_from_sensor=mounting.tolist(),
                    actual_module_id=binding['actual_module_id'], hand_side=side,
                    inward_normal_sensor=[0., 0., 1.],
                    taxel_order_verified=checks['vendor_serial_order_supported'],
                    taxel_order_evidence=evidence['taxel_order_evidence'],
                    mounting_method='measured casing edge and paired gap; selected URDF frame',
                    description='实际模块{}；厂家原编号未镜像重排，安装变换按本轮实物核对计算'.format(binding['actual_module_id']))
    result['prior_template_assumptions'] = result.pop('layout_assumption', [])
    result.update(calibrated=all(checks.values()), calibration_checks=checks,
                  description='2026-12-15实物尺量、独立按压方向与厂家模型组合的安装配置',
                  calibration_method='user_measured_dimensions_and_vendor_geometry',
                  calibration_evidence=evidence.get('source_files', []),
                  measurement_uncertainty_m=None,
                  precision_note='尺量误差和绝对点云精度尚未独立评估；不据此承诺亚毫米位姿精度',
                  reference_measurement=dict(width_m=width, soft_gap_m=gap,
                                             width_minus_gap_m=width-gap),
                  runtime_motion_sent=False)
    return result


def inspect_measured_mount(geometry, constraints, boundary, kinematics, width):
    """Independently inspect physical planes after the actual URDF transforms."""
    links = kinematics.forward(dict(zip(geometry['finger_joint_names'], [width/2]*2)))
    hand = transform(links['fer_hand'])
    surfaces, directions, square_heights, determinants = {}, {}, {}, {}
    for key in ('13', '17'):
        info = geometry['modules'][key]
        mounted = np.linalg.inv(hand) @ transform(links[info['link']]) @ transform(info['link_from_sensor'])
        determinants[key] = float(np.linalg.det(mounted[:3, :3]))
        surface = mounted @ [boundary['surface_centre_x_m'], 0., boundary['surface_z_m'], 1.]
        edge = mounted @ [boundary['surface_centre_x_m'], boundary['square_edge_y_m'], boundary['surface_z_m'], 1.]
        surfaces[key] = surface[:3].tolist()
        directions[key] = (mounted[:3, :3] @ info['inward_normal_sensor']).tolist()
        square_heights[key] = float(edge[2])
    predicted_gap = surfaces['13'][1]-surfaces['17'][1]
    original_width = constraints['paired_robot_width_m']
    expected_gap = width-(original_width-constraints['confirmed_by_user']['soft_face_gap_m'])
    if (not np.isclose(predicted_gap, expected_gap, atol=1e-8) or
            not np.allclose(directions['13'], [0., -1., 0.], atol=1e-8) or
            not np.allclose(directions['17'], [0., 1., 0.], atol=1e-8) or
            any(not np.isclose(d, 1., atol=1e-8) for d in determinants.values())):
        raise ValueError('复算安装的间距、相向法线或右手旋转不一致')
    return dict(width_m=width, predicted_soft_gap_m=predicted_gap,
                gap_is_new_measurement=False, surface_centres_hand_m=surfaces,
                inward_normals_hand=directions, square_edge_heights_hand_m=square_heights,
                rotation_determinants=determinants)
