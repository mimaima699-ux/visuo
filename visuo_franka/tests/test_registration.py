import json

import numpy as np
import pytest
import trimesh

from test_tactile import packet, robot, calibrated_geometry
from tactile_pose import analyze, contact_points
from tactile_registration import fit_cloud, inspect_cloud, write_ply


def test_contact_point_metadata_retains_real_taxel_identity(tmp_path):
    geometry,kin=calibrated_geometry(tmp_path)
    records=contact_points(packet(force=.3),robot(),geometry,kin,include_metadata=True)
    assert records[0]['taxel_index']==7 and records[0]['module_id']==13
    assert records[0]['session_id']=='test'
    assert len(records[0]['point_base_m'])==3


def test_multiple_event_cloud_requires_same_fixed_object(tmp_path):
    geometry,_=calibrated_geometry(tmp_path)
    rows=[dict(type='stop',reason='contact_modules_13',timestamp_s=0.,
               tactile=packet(sequence=i,force=.3),robot=robot()) for i in (1,2)]
    events=tmp_path/'events.jsonl';events.write_text('\n'.join(json.dumps(v) for v in rows))
    result=analyze([events],tmp_path/'calibrated.json')
    assert result['status']=='needs_fixed_object_confirmation'
    result=analyze([events],tmp_path/'calibrated.json',fixed_object_confirmed=True)
    assert result['geometry_calibrated'] and result['unique_contact_pose_count']==2
    assert len(result['contact_points_base_m'])==1
    assert len(result['contact_records'])==2


def test_unknown_geometry_never_yields_cad_pose_or_ply(tmp_path):
    _,problem=inspect_cloud(dict(status='contact_detection_only'))
    assert problem['status']=='needs_calibrated_contact_cloud'
    with pytest.raises(ValueError):write_ply(tmp_path/'empty.ply',[])


def test_small_or_collinear_cloud_rejected():
    base=dict(geometry_calibrated=True,fixed_object_confirmed=True,unique_contact_pose_count=3)
    _,problem=inspect_cloud(dict(base,contact_points_base_m=[[0,0,0]]*4))
    assert problem['status']=='insufficient_contacts'
    _,problem=inspect_cloud(dict(base,contact_points_base_m=[[i*.001,0,0] for i in range(12)]))
    assert problem['status']=='collinear_contacts'


def test_partial_plane_fit_stays_ambiguous_and_nonexecutable():
    x,y=np.meshgrid(np.linspace(-.012,.012,4),np.linspace(-.008,.008,3))
    points=np.column_stack((x.ravel(),y.ravel(),np.full(x.size,.015)))
    cloud=dict(geometry_calibrated=True,fixed_object_confirmed=True,
               unique_contact_pose_count=3,contact_points_base_m=points.tolist())
    mesh=trimesh.creation.box(extents=[.04,.03,.03])
    result=fit_cloud(cloud,mesh)
    assert result['status'] in ('partial_pose_constraints','ambiguous_pose_candidates')
    assert result['candidates'][0]['rmse_m']<.001
    assert result['full_object_pose_available'] is result['executable'] is False


def test_ply_preserves_metric_coordinates_and_refuses_overwrite(tmp_path):
    path=tmp_path/'cloud.ply';write_ply(path,[[.01,.02,.03]])
    assert 'element vertex 1' in path.read_text()
    assert '.010000000' in path.read_text()
    with pytest.raises(FileExistsError):write_ply(path,[[0,0,0]])
