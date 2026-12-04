#!/usr/bin/env python3
"""Independent PhysX force/taxel smoke test, not a Franka grasp or GEN3 model."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'visuo_tactile_panda'))


def main(out):
    from env.isaac_bootstrap import bootstrap_simulation_app, close_simulation_app
    from env.tactile_sensor import PaxiniPX6AXSensor
    bootstrap_simulation_app(headless=True, width=640, height=480)
    from isaacsim.core.api import World
    from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    from isaacsim.core.prims import RigidPrim
    world = World(stage_units_in_meters=1., physics_dt=1/240., rendering_dt=1/60.)
    pad = world.scene.add(FixedCuboid(prim_path='/World/Pad', name='pad',
        position=np.array([0., 0., .098]), scale=np.array([.0241,.0288,.004])))
    cube = world.scene.add(DynamicCuboid(prim_path='/World/Probe', name='probe',
        position=np.array([0., 0., .14]), scale=np.array([.012,.012,.012]), mass=.1))
    # Default centimeter-scale contact margins are too large for tactile pads.
    pad.set_contact_offset(.0005)
    pad.set_rest_offset(0.)
    cube.set_contact_offset(.0005)
    cube.set_rest_offset(0.)
    monitor = world.scene.add(RigidPrim('/World/Probe', name='contact_monitor',
        contact_filter_prim_paths_expr=['/World/Pad'], max_contact_count=64))
    world.reset()
    sensor = PaxiniPX6AXSensor('test_pad', force_threshold=.01)
    layout = json.loads((ROOT/'visuo_franka/web/layout.json').read_text())
    p = np.array(layout['points_mm_assumed'])*.001
    xy = p[:,:2]-.5*(p[:,:2].min(0)+p[:,:2].max(0))
    # Test mounting explicitly defined in world; not the real gripper mounting.
    sensor._taxel_local = np.column_stack((xy, np.full(135,.1)))
    records = []
    try:
        for x in (-.004, 0., .004):
            cube.set_world_pose(np.array([x,0.,.14]), np.array([1.,0.,0.,0.]))
            cube.set_linear_velocity(np.zeros(3)); cube.set_angular_velocity(np.zeros(3))
            readings = []
            first_contacts = None
            for i in range(180):
                world.step(render=False)
                force, points, normals, distance, counts, starts = monitor.get_contact_force_data(dt=1/240.)
                count = int(np.asarray(counts).ravel()[0])
                start = int(np.asarray(starts).ravel()[0])
                xyz = np.asarray(points)[start:start+count]
                forces = np.abs(np.asarray(force)[start:start+count].ravel())
                if i == 3:
                    first_contacts = count
                if i >= 150:
                    taxels = sensor.map_contacts_to_taxels(np.eye(4), list(xyz),
                        contact_forces=list(forces), max_assoc_dist=.004)
                    readings.append(dict(force_n=float(forces.sum()),
                        manifold_count=count, active_indices=np.flatnonzero(taxels.contact_mask).tolist(),
                        raw_points_world_m=xyz.tolist()))
            mean = float(np.mean([r['force_n'] for r in readings]))
            records.append(dict(offset_x_m=x, unloaded_contact_count=first_contacts,
                mean_normal_force_n=mean, expected_weight_n=.981,
                relative_force_error=abs(mean-.981)/.981, final=readings[-1]))
        report = dict(test='PhysX cube resting on pad under gravity', simulated=True,
            physical_contact_used=True, ideal_sdf_used=False, taxel_count=135,
            contact_offset_m=.0005,
            passed=all(r['relative_force_error']<.2 and r['unloaded_contact_count']==0
                       and len(r['final']['active_indices'])>0 for r in records), records=records,
            limitations=['Rigid cube and planar pad; not yellow CAD grasp',
                'Nearest taxel mapping of PhysX manifold; not a calibrated GEN3 elastic sensor',
                'Force validity here does not validate tactile CAD pose estimation'])
        out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print(json.dumps(report,ensure_ascii=False,indent=2), flush=True)
    finally:
        world.stop()
        close_simulation_app()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    main(args.output)
