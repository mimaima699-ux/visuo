#!/usr/bin/env python3
"""Simulation-only tactile/CAD experiment. No ROS, no real hardware commands.

Collection uses an ideal mesh distance sensor and prescribed fixture position.
Registration sees only active taxel world coordinates and the unposed CAD.
Ground truth is stored separately and used only by the evaluator.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / 'visuo_tactile_panda'
sys.path.insert(0, str(SIM))
from tactile_registration import fit_cloud, write_ply


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def load_mesh():
    m = trimesh.load(ROOT/'pose6d_share/models/cad/zhu_pian.obj', force='mesh')
    m.apply_scale(.001)
    return m


def collect(out, gui):
    from configs.defaults import load_config
    from env import create_panda_env
    from env.franka_kin import fk_tcp, ik_tcp
    from env.isaac_env import _mat_to_quat_wxyz
    from sensors.scene_sdf import ScenePart
    from scripts.run_contact_mapping_demo import _apply_tactile_config

    cfg = load_config()
    _apply_tactile_config(cfg, 'isaac', gui)
    mesh = load_mesh()
    part = ScenePart('yellow', 'target', mesh, np.array([1., .8, .1]))
    layout = json.loads((ROOT/'visuo_franka/web/layout.json').read_text())
    vendor = np.asarray(layout['points_mm_assumed']) * .001
    # Vendor planar x/y become pad x/z; do not import unverified hardware mount.
    xy = vendor[:, :2] - .5*(vendor[:, :2].min(0)+vendor[:, :2].max(0))
    local = np.column_stack((xy[:, 0], np.zeros(len(xy)), xy[:, 1]))
    frames, points = [], []
    home = np.asarray(cfg['robot']['home_joints'])
    with create_panda_env(backend='isaac', config=cfg, gui=gui) as env:
        env.reset('005_tomato_soup_can')
        pads = env.get_pad_poses()
        center = .5*(pads['left'][:3, 3]+pads['right'][:3, 3])
        truth = np.eye(4)
        truth[:3, :3] = Rotation.from_euler('xyz', [13, -17, 29], degrees=True).as_matrix()
        truth[:3, 3] = center
        env._world.scene.remove_object(env._object.name)
        import omni.usd
        from pxr import UsdGeom
        from isaacsim.core.prims import SingleXFormPrim
        stage = omni.usd.get_context().get_stage()
        path = '/World/YellowValidation'
        UsdGeom.Xform.Define(stage, path)
        env._define_usd_mesh(stage, path+'/mesh', mesh, [1., .8, .1], False)
        obj = SingleXFormPrim(prim_path=path, name='yellow_validation')
        obj.set_world_pose(center, _mat_to_quat_wxyz(truth[:3, :3]))
        env._object = obj
        for sensor in env.sensors.values():
            sensor._taxel_local = local.copy()
            sensor._grid_shape = (1, 135)

        def sense():
            result = {}
            for side, T in env.get_pad_poses().items():
                world = env.sensors[side].taxel_points_world(T)
                d = part.exact_sdf((world-center) @ truth[:3, :3])
                # Absolute surface band prevents deep penetration becoming contact.
                active = np.abs(d) <= .00035
                result[side] = (world, d, active)
            return result

        for tilt in (-25., 0., 25.):
            for yaw in (-75., -37.5, 0., 37.5, 75.):
                for offset in (-.008, .008):
                    fid = len(frames)
                    qseed = home.copy()
                    qseed[4] += np.deg2rad(tilt)
                    qseed[6] += np.deg2rad(yaw)
                    target = fk_tcp(qseed)
                    target[:3, 3] = center + offset*target[:3, 2]
                    q = ik_tcp(target, qseed)
                    if q is None:
                        frames.append(dict(id=fid, status='ik_failed'))
                        print(f'[probe {fid+1}/30] ik_failed', flush=True)
                        continue
                    # Prescribed independent probes: reset to open pose; no claim
                    # that the transfer between probes is collision-free planned.
                    env._set_arm_joints(q)
                    env._set_gripper(.08)
                    env.step(2)
                    readings = sense()
                    stop = 'travel_limit'
                    width = .08
                    for width in np.arange(.08, .0079, -.0005):
                        env._set_arm_joints(q)
                        env._set_gripper(float(width))
                        env.step(1)
                        readings = sense()
                        minimum = min(float(v[1].min()) for v in readings.values())
                        if minimum <= .00015:
                            stop = 'ideal_contact' if minimum >= -.0005 else 'penetration_rejected'
                            break
                    row = dict(id=fid, tilt_deg=tilt, yaw_deg=yaw, offset_m=offset,
                               status=stop, width_m=float(width),
                               q_rad=env.get_joint_positions().tolist(), pads={})
                    for side, (world, d, active) in readings.items():
                        row['pads'][side] = dict(min_distance_m=float(d.min()),
                                                 active_indices=np.flatnonzero(active).tolist())
                        if stop == 'ideal_contact':
                            points.extend(world[active].tolist())
                    frames.append(row)
                    save(out/'frames_partial.json', frames)
                    print(f"[probe {fid+1}/30] {stop}, points={len(points)}", flush=True)
        p = np.asarray(points).reshape(-1, 3)
        if len(p):
            _, keep = np.unique(np.round(p/.0005).astype(int), axis=0, return_index=True)
            p = p[keep]
        cloud = dict(contact_points_base_m=p.tolist(), geometry_calibrated=True,
                     fixed_object_confirmed=True,
                     unique_contact_pose_count=sum(f['status']=='ideal_contact' for f in frames),
                     calibration_scope='simulation_only; hardware layout/mount not calibrated',
                     tactile_source='ideal_mesh_distance_binary; no force physics',
                     visual_used=False, simulated=True)
        save(out/'cloud.json', cloud)
        save(out/'frames.json', frames)
        save(out/'ground_truth.json', dict(pose_base_object=truth.tolist(),
             planning_uses_fixture_center=True, transfers='independent_pose_resets',
             mesh='pose6d_share/models/cad/zhu_pian.obj', mesh_scale_m=.001,
             layout_source='visuo_franka/web/layout.json', layout_hardware_calibrated=False))
        if len(p):
            write_ply(out/'contacts.ply', p)
            env.draw_debug_points(p, size=5)
        print(f'[collected] {len(p)} unique contacts', flush=True)


def evaluate(out):
    cloud = json.loads((out/'cloud.json').read_text())
    mesh = load_mesh()
    start = time.monotonic()
    # No truth or collection object poses passed to the estimator.
    result = fit_cloud(cloud, mesh, max_candidates=24)
    result['runtime_s'] = time.monotonic()-start
    save(out/'registration.json', result)
    truth = np.asarray(json.loads((out/'ground_truth.json').read_text())['pose_base_object'])
    model, _ = trimesh.sample.sample_surface(mesh, 3000, seed=77)
    gt = model@truth[:3, :3].T+truth[:3, 3]
    tree = cKDTree(gt)
    scores = []
    for i, candidate in enumerate(result.get('candidates', [])):
        T = np.asarray(candidate['pose_base_object'])
        predicted = model@T[:3, :3].T+T[:3, 3]
        scores.append(dict(rank=i+1, translation_error_mm=float(np.linalg.norm(T[:3, 3]-truth[:3, 3])*1000),
            rotation_error_deg=float(np.rad2deg(Rotation.from_matrix(T[:3, :3]@truth[:3, :3].T).magnitude())),
            add_mm=float(np.linalg.norm(predicted-gt, axis=1).mean()*1000),
            adds_mm=float(tree.query(predicted)[0].mean()*1000),
            surface_rmse_mm=candidate['rmse_m']*1000))
    report = dict(simulated=True, visual_used=False, physical_force_validated=False,
                  estimator_status=result['status'], point_count=len(cloud['contact_points_base_m']),
                  contact_pose_count=cloud['unique_contact_pose_count'], candidates=scores,
                  registration_runtime_s=result['runtime_s'],
                  limitations=['Ideal binary distance sensor, not GEN3 force response',
                    'Known fixed fixture center used for probe placement, not estimator initialization',
                    'Independent pose resets; no autonomous collision-free approach validated',
                    'Positive contacts only; multiple poses may fit'])
    save(out/'evaluation.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if scores:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        p = np.asarray(cloud['contact_points_base_m'])
        T = np.asarray(result['candidates'][0]['pose_base_object'])
        est = model@T[:3, :3].T+T[:3, 3]
        fig = plt.figure(figsize=(12, 5))
        for n, (a,b) in enumerate(((0,1),(0,2)), 1):
            ax = fig.add_subplot(1,2,n)
            ax.scatter(gt[:,a]*1000,gt[:,b]*1000,s=1,c='lightgray',label='Ground truth CAD')
            ax.scatter(est[:,a]*1000,est[:,b]*1000,s=1,c='tab:orange',alpha=.4,label='Top estimated CAD')
            ax.scatter(p[:,a]*1000,p[:,b]*1000,s=9,c='tab:blue',label='Active taxels')
            ax.set_xlabel('XYZ'[a]+' (mm)'); ax.set_ylabel('XYZ'[b]+' (mm)')
            ax.set_aspect('equal'); ax.legend(fontsize=8)
        fig.suptitle('Ideal tactile / CAD registration — simulation only')
        fig.tight_layout(); fig.savefig(out/'comparison.png', dpi=160); plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['collect', 'evaluate'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gui', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == 'collect':
        if (args.output/'cloud.json').exists():
            parser.error('Use a new output directory; collection already exists')
        collect(args.output, args.gui)
    else:
        evaluate(args.output)
