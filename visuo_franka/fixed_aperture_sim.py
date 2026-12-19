#!/usr/bin/env python3
"""Ideal independent fixed-opening touch experiment, no ROS/serial imports.

The plant has the true CAD pose. Only measured taxel positions at first touch
are returned to the explorer. Planner ray predictions are never observations.
This tests decision/estimation limits, not real force, deformation or dynamics.
"""
import argparse
from pathlib import Path
import time

import numpy as np
import trimesh

from adaptive_touch import CADSurface, pose_error
from fixed_aperture_planner import FixedApertureExplorer
from tactile_core import atomic_json
from trajectory import transform


class IdealHand:
    def forward(self, positions):
        links = {}
        for key, joint, sign in [('left', 'q1', 1), ('right', 'q2', -1)]:
            t = np.eye(4); t[1, 3] = sign*positions[joint]
            links[key] = t
        return links


def synthetic_setup(gap):
    # Synthetic verified coordinates, NOT the actual PaXini installation.
    grid = [[x, 0., z] for x in np.linspace(-.020, .020, 15) for z in np.linspace(-.017, .017, 9)]
    g = dict(calibrated=True, finger_joint_names=['q1', 'q2'], modules={})
    for key, link, sign in [('13', 'left', -1), ('17', 'right', 1)]:
        g['modules'][key] = dict(link=link, link_from_sensor=np.eye(4).tolist(),
            taxel_positions_m=grid, taxel_order_verified=True, inward_normal_sensor=[0., sign, 0.])
    r = dict(O_T_EE=np.eye(4).tolist(), F_T_EE=np.eye(4).tolist(), width_m=gap,
             finger_positions_m=[gap/2]*2)
    return g, IdealHand(), r


def independent_touch(mesh, true_pose, taxels_ee, waypoint, direction, travel):
    """Independent slow analytic plant, not FixedApertureProbe.predict."""
    obj, hand = transform(true_pose), transform(waypoint)
    origins = np.asarray(taxels_ee) @ hand[:3, :3].T+hand[:3, 3]
    local = (origins-obj[:3, 3]) @ obj[:3, :3]
    ray = np.asarray(direction) @ obj[:3, :3]
    # trimesh SI precision differs; explicitly use mm for this independent plant.
    query = mesh.copy(); query.apply_scale(1000.)
    hit, ids, _ = query.ray.intersects_location(local*1000., np.repeat(ray[None], len(local), axis=0), multiple_hits=False)
    distances = np.full(len(origins), np.inf)
    if len(ids):
        distances[ids] = (hit*.001-local[ids]) @ ray
    valid = (distances >= 0) & (distances <= travel)
    first = float(np.min(distances[valid])) if valid.any() else float(travel)
    measured_pose = hand.copy(); measured_pose[:3, 3] += first*np.asarray(direction)
    # Only taxels which physically reach the first surface, within 10 microns.
    active = valid & (distances <= first+.00001)
    measured = origins[active]+first*np.asarray(direction)
    return measured_pose, measured


def run(mesh_path, output, seconds=90.):
    output.mkdir(parents=True, exist_ok=False)
    mesh = trimesh.load(mesh_path, force='mesh'); mesh.apply_scale(.001)
    g, kin, robot = synthetic_setup(float(mesh.extents[1]+.003))
    truth = np.eye(4)
    explorer = FixedApertureExplorer(CADSurface(mesh), g, kin, robot, lambda *_:True)
    records, began = [], time.monotonic()
    atomic_json(output/'evaluation_truth.json', dict(pose_base_object=truth.tolist(), used_by_planner=False))
    while time.monotonic()-began < seconds:
        decision = explorer.propose(robot)
        if decision['action'] == 'stop': break
        waypoint = transform(decision['waypoint_hand_pose_base'])
        side = 0 if decision['pad_module_id'] == '13' else 1
        taxels = explorer.probe.origins[135*side:135*(side+1)]
        measured_pose, points = independent_touch(mesh, truth, taxels, waypoint,
            decision['probe_direction_base'], decision['max_probe_travel_m'])
        state = explorer.observe(dict(points_base_m=points.tolist(), hand_pose_base=measured_pose.tolist(),
            geometry_verified=True, fixed_object=True, synchronized=True,
            source='independent_ideal_plant_measured_taxel_locations'))
        records.append(dict(decision=decision, measured_contact_count=len(points), state=state))
        # Model only proven-unloaded retreat; physical force proof is tested separately.
        if len(points): measured_pose[:3, 3] -= .0007*np.asarray(decision['probe_direction_base'])
        robot = dict(robot, O_T_EE=measured_pose.tolist())
        atomic_json(output/'rounds.json', records)
    else:
        decision = dict(action='stop', complete=False, full_object_pose_available=False, reason='offline_time_budget')
    belief = explorer.belief
    assessment = None if belief is None else belief.assess()
    error = None if assessment is None else pose_error(assessment['pose_base_object'], truth)
    summary = dict(hardware_accessed=False, visual_used=False, synthetic_mount=True,
        physical_force_and_retreat_dynamics_simulated=False,
        independent_measurement_source=True, gripper_commanded=False, width_m=robot['width_m'],
        rounds=len(records), decision=decision, state=assessment,
        evaluation_only_error=None if error is None else dict(translation_m=error[0], rotation_rad=error[1]),
        elapsed_s=time.monotonic()-began,
        completed=decision.get('complete') is True)
    atomic_json(output/'summary.json', summary)
    points = [] if belief is None else [p.tolist() for p in belief.points]
    atomic_json(output/'measured_contacts.json', dict(source='independent_ideal_plant', points_base_m=points))
    print(summary['rounds'], summary['completed'], decision['reason'], error, flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mesh', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seconds', type=float, default=90.)
    a = p.parse_args()
    run(a.mesh, a.output, a.seconds)
