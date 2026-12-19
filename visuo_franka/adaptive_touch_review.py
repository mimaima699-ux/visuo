#!/usr/bin/env python3
"""Review real scan observations and deployment gaps without sending commands."""
import argparse
import json
from pathlib import Path

import trimesh

from adaptive_touch import CADSurface, PoseBelief, deployment_gaps
from tactile_pose import contact_points, load_geometry
from close_patch_policy import checked_packet, metrics
from trajectory import transform


def spatial_observation(packet, robot, geometry, kinematics, site_pose, fixed_object):
    """Real packet -> verified base contacts. Force is not a depth measurement."""
    checked_packet(packet, packet['sample_finished_monotonic_s'], packet['session_id'])
    records = contact_points(packet, robot, geometry, kinematics, include_metadata=True)
    active = {k:set(v['active']) for k,v in metrics(packet).items()}
    records = [r for r in records if r['taxel_index'] in active[str(r['module_id'])]]
    return dict(points_base_m=[r['point_base_m'] for r in records],
        hand_pose_base=transform(site_pose).tolist(), geometry_verified=geometry['calibrated'],
        fixed_object=bool(fixed_object), synchronized=True, stop_confirmed=True,
        source='real_tactile_with_verified_mount_and_measured_robot_pose')


def review(session, geometry_path, fixed_object=False, initial_poses_path=None, mesh_path=None):
    geometry = json.loads(geometry_path.read_text())
    # The actual current adapter has these limitations; a reviewed plan cannot
    # silently promote it to a controller with rotation or a checked environment.
    motion = dict(supports_rotation=False, supports_retract_reapproach=False,
                  loaded_unloaded_cycle_validated=False, pose_search_prior_verified=False)
    gaps = deployment_gaps(geometry, {}, motion)
    result = dict(schema='adaptive-touch-real-session-review-v1', robot_commanded=False,
        real_execution_ready=not gaps, gaps=gaps, fixed_object_confirmed=bool(fixed_object),
        autonomous_motion_connected=False, full_object_pose_available=False)
    path = session/'control'/'contact_observations.jsonl'
    result['recorded_contact_observation_count'] = (sum(bool(l.strip()) for l in path.read_text().splitlines())
                                                    if path.exists() else 0)
    if geometry.get('calibrated') is not True:
        result.update(status='needs_verified_sensor_geometry',
            explanation='当前仅有局部测点/假设安装，不能伪造基座坐标或以此自主移动。')
        return result
    cfg, kinematics = load_geometry(geometry_path)
    if not fixed_object:
        result['status'] = 'needs_fixed_object_confirmation'
        return result
    if not initial_poses_path or not mesh_path:
        result['status'] = 'needs_initial_pose_hypotheses_and_cad'
        return result
    seeds = json.loads(initial_poses_path.read_text())['poses_base_object']
    mesh = trimesh.load(mesh_path, force='mesh')
    mesh.apply_scale(.001)
    belief = PoseBelief(CADSurface(mesh), seeds)
    states = []
    for folder in sorted((session/'control/sites').glob('*')):
        summary = json.loads((folder/'summary.json').read_text())
        if summary.get('stop_confirmed') is not True or summary.get('error'):
            result.update(status='capture_fault', site=str(folder))
            return result
        points, site = [], None
        seen = set()
        for line in (folder/'events.jsonl').read_text().splitlines():
            row = json.loads(line)
            if row.get('type') != 'press_sample' or not row.get('accepted'):
                continue
            p, r = row['tactile'], row['robot']
            key = (p['session_id'], p['sequence'])
            if key in seen:
                continue
            seen.add(key)
            sample = spatial_observation(p, r, cfg, kinematics, r['O_T_EE'], fixed_object)
            points.extend(sample['points_base_m'])
            site = r['O_T_EE']
        if site is not None:
            states.append(belief.observe(dict(points_base_m=points, hand_pose_base=site,
                geometry_verified=True, fixed_object=True, synchronized=True)))
    result.update(status='offline_belief_review', belief_updates=states,
                  final_state=belief.assess(), full_object_pose_available=False)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session', type=Path, required=True)
    p.add_argument('--geometry', type=Path, required=True)
    p.add_argument('--fixed-object', action='store_true')
    p.add_argument('--initial-poses', type=Path)
    p.add_argument('--mesh', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = review(a.session, a.geometry, a.fixed_object, a.initial_poses, a.mesh)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=False))
