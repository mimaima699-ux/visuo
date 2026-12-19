#!/usr/bin/env python3
"""Closed-loop ideal CAD contact validation, no ROS/Isaac/real motion.

Ground truth is confined to the sensor adapter and final evaluator. The planner
receives a deliberately imperfect local initial hypothesis set, not true pose.
Collision scope is deliberately only a synthetic empty bounded workspace.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from adaptive_touch import (AdaptiveExplorer, CADSurface, ExplorerConfig,
    ParallelJawProbe, PoseBelief, moved, pose_error, run_closed_loop, tactile_initial_hypotheses)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def validate(output, mesh_path=None, sites=8, small_steps=False, tactile_bootstrap=False):
    output.mkdir(parents=True, exist_ok=False)
    mesh = (trimesh.load(mesh_path, force='mesh') if mesh_path else
            trimesh.creation.box(extents=[30., 19., 36.]))
    mesh.apply_scale(.001)
    # Origin recentering is part of this synthetic test's object frame only.
    center = mesh.bounds.mean(axis=0)
    mesh.apply_translation(-center)
    surface = CADSurface(mesh)
    cfg = (ExplorerConfig.small_translation(max_sites=sites) if small_steps else
           ExplorerConfig(max_sites=sites, max_empty_sites=3))
    initial = moved(np.eye(4), [.0005, -.0004, .0003], np.deg2rad([2., -3., 4.]))
    seeds = [moved(initial, [0, 0, 0], np.deg2rad(v))
             for v in ([0, 0, 0], [0, 0, 12], [0, 0, -12])]
    x, z = np.meshgrid(np.linspace(-.025, .025, 11), np.linspace(-.024, .024, 9))
    probe = ParallelJawProbe(np.column_stack((x.ravel(), z.ravel())), open_gap_m=.07)
    anchor = np.eye(4)

    # Only the sensor/evaluator below receive this pose. No physical force model.
    truth = moved(np.eye(4), [0, 0, 0], np.deg2rad([4., -2., 8.]))
    if tactile_bootstrap:
        first_reading = probe.predict(surface, truth, anchor)
        initialization = tactile_initial_hypotheses(surface, first_reading['points'], anchor)
        seeds = initialization['poses']
        save(output/'tactile_initialization.json', initialization)
    belief = PoseBelief(surface, seeds, cfg)
    explorer = AdaptiveExplorer(belief, probe, anchor, lambda *_:True,
        translation_axes_base=[[1., 0., 0.], [0., 0., 1.]] if small_steps else None)
    rows = []
    decision_at = [time.monotonic()]
    actual_hand = [anchor.copy()]
    def record(kind, **data):
        if kind == 'belief_update':
            data['fit_duration_s'] = time.monotonic()-decision_at[0]
            decision_at[0] = time.monotonic()
        if kind == 'decision':
            data['decision_duration_s'] = time.monotonic()-decision_at[0]
            decision_at[0] = time.monotonic()
        rows.append(dict(type=kind, **data))
        (output/'events.jsonl').write_text(''.join(json.dumps(r, allow_nan=False)+'\n' for r in rows))
        if kind == 'belief_update':
            print('site {}: points={}, rank={}, reason={}'.format(data['state']['site_count'],
                data['state']['point_count'], data['state']['local_constraint_rank'], data['state']['reason']), flush=True)
        if kind == 'decision':
            print('  next: '+data['decision']['action'], flush=True)
    def capture(hand):
        if max(pose_error(hand, actual_hand[0])) > 1e-6:
            raise RuntimeError('测试运动状态与请求不符')
        reading = probe.predict(surface, truth, actual_hand[0])
        return dict(points_base_m=reading['points'].tolist(), hand_pose_base=actual_hand[0].tolist(),
            geometry_verified=True, fixed_object=True, synchronized=True, stop_confirmed=True,
            sensor_scope='ideal independent ray/CAD intersections; not force physics')
    def release():
        return dict(unloaded=True, stop_confirmed=True, synthetic=True)
    def move(start, target):
        # Pose assignment is an ideal motion adapter, not a collision/IK test.
        if small_steps:
            from tactile_small_step import SmallStepBounds
            SmallStepBounds().check(start, target, anchor)
        actual_hand[0] = target.copy()
        return dict(completed=True, stop_confirmed=True, synthetic=True)
    decision = run_closed_loop(explorer, capture, release, move, record)
    final = belief.assess()
    dt, dr = pose_error(np.asarray(final['pose_base_object']), truth)
    summary = dict(mode='ideal_geometry_closed_loop', robot_commanded=False, isaac_sim_used=False,
        physical_force_validated=False, geometry_scope='synthetic verified geometry only',
        mesh=str(mesh_path) if mesh_path else 'synthetic rectangular box',
        visual_used=False, small_steps=small_steps,
        initial_pose_scope=('actual ideal contacts and known CAD, finite coarse tactile search' if tactile_bootstrap else
                            'local imperfect pose hypotheses supplied, no global tactile initialization'),
        decision=decision, final_state=final,
        evaluation_only=dict(translation_error_m=dt, rotation_error_deg=float(np.rad2deg(dr))),
        limitations=['No force, compliance, drift, taxel wiring or real motion validation',
            'Motion adapter sets independent unloaded poses; no swept-volume obstacle check',
            'Finite seed search/local Jacobian cannot certify global pose uniqueness',
            'No-contact readings are recorded as empty visits, not non-contact factors'])
    save(output/'summary.json', summary)
    save(output/'contacts.json', dict(points_base_m=[p.tolist() for p in belief.points],
                                     simulated=True, sensor='ideal ray contacts'))
    save(output/'ground_truth_evaluation_only.json', dict(pose=truth.tolist(), cad_center_offset_m=center.tolist()))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11, 4.5))
    ax = fig.add_subplot(121, projection='3d')
    points = np.asarray(belief.points)
    if len(points):
        ax.scatter(*points.T*1000., c=np.arange(len(points)), s=12, cmap='viridis')
    ax.set(xlabel='X (mm)', ylabel='Y (mm)', zlabel='Z (mm)', title='Measured ideal contacts')
    ax2 = fig.add_subplot(122)
    states = [r['state'] for r in rows if r['type'] == 'belief_update']
    ax2.plot([r['site_count'] for r in states], [r['local_constraint_rank'] for r in states], 'o-')
    ax2.set(xlabel='Adaptive contact round', ylabel='Local constraint rank', ylim=(0, 6.5),
            title='Rank is only one stop condition')
    fig.suptitle('Adaptive selection — ideal geometry, no robot/force physics')
    fig.tight_layout()
    fig.savefig(output/'adaptive_contacts.png', dpi=150)
    plt.close(fig)
    print(json.dumps(dict(stop_reason=decision['reason'], complete=final['complete'],
        sites=final['site_count'], points=final['point_count'], evaluation=summary['evaluation_only'])), flush=True)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mesh', type=Path)
    p.add_argument('--max-sites', type=int, default=8)
    p.add_argument('--small-steps', action='store_true')
    p.add_argument('--tactile-bootstrap', action='store_true')
    a = p.parse_args()
    validate(a.output, a.mesh, a.max_sites, a.small_steps, a.tactile_bootstrap)
