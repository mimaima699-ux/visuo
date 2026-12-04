#!/usr/bin/env python3
"""Sparse tactile surface to known CAD, offline candidates with ambiguity checks."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import trimesh

from trajectory import transform


def write_ply(path, points):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('点云必须是非空有限Nx3米制坐标')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='ascii') as stream:
        stream.write('ply\nformat ascii 1.0\ncomment tactile contact estimates in robot base; meters\n')
        stream.write('element vertex {}\nproperty double x\nproperty double y\nproperty double z\nend_header\n'.format(len(points)))
        for p in points:
            stream.write('{:.9f} {:.9f} {:.9f}\n'.format(*p))


def principal_axes(points):
    center = np.mean(points,axis=0)
    _,_,v = np.linalg.svd(points-center,full_matrices=False)
    axes = v.T
    if np.linalg.det(axes)<0: axes[:,-1]*=-1
    return center,axes


def rotation_seeds():
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1,1),repeat=3):
            r=np.eye(3)[:,permutation]@np.diag(signs)
            if np.linalg.det(r)>0:yield r


def inspect_cloud(cloud):
    points=np.asarray(cloud.get('contact_points_base_m',[]),dtype=float)
    if points.size==0:
        return None,dict(status='needs_calibrated_contact_cloud',reason='尚无真实空间触点；力值/测点编号不能替代空间位置')
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError('空间接触点格式无效')
    if cloud.get('geometry_calibrated') is not True or cloud.get('fixed_object_confirmed') is not True:
        return None,dict(status='needs_calibration_and_fixed_object',reason='需已验证几何和同一固定物体记录')
    if len(points)<12 or cloud.get('unique_contact_pose_count',0)<3:
        return None,dict(status='insufficient_contacts',point_count=len(points),
                         reason='配准入口至少12个不同触点、3轮接触；这是计算下限，不保证唯一位姿')
    eigen=np.linalg.eigvalsh(np.cov(points.T))
    if eigen[-2]<1e-8:
        return None,dict(status='collinear_contacts',reason='接触近似一条线，姿态无法可靠约束')
    return points,None


def fit_cloud(cloud, mesh, max_candidates=5):
    common=dict(schema='visuo-tactile-cad-fit-v1',visual_used=False,
                executable=False,full_object_pose_available=False,
                inferred_full_shape=False,
                explanation='将局部触点与已知CAD配准；候选姿态不能证明未接触表面被测得，低残差不证明唯一解。')
    points,problem=inspect_cloud(cloud)
    if problem:return dict(common,**problem)
    if not isinstance(mesh,trimesh.Trimesh) or not mesh.is_watertight or not np.isfinite(mesh.vertices).all():
        raise ValueError('需有限封闭三角网格')
    if not 0.001<=max(mesh.extents)<=0.5:
        raise ValueError('CAD尺寸不在1–500mm范围，请核对--mesh-scale-m')
    center,axes=principal_axes(points)
    sampled,_=trimesh.sample.sample_surface(mesh,3000,seed=42)
    model_center,model_axes=principal_axes(sampled)
    scale=max(float(max(mesh.extents)),0.01)
    model_radius=float(np.linalg.norm(mesh.bounds[1]-mesh.bounds[0]))
    # trimesh uses absolute tolerances. Query in millimeters so small CAD
    # triangles are not spuriously treated as degenerate at meter scale.
    query_mesh=mesh.copy()
    query_mesh.apply_scale(1000.)
    proximity=trimesh.proximity.ProximityQuery(query_mesh)

    def surface(local):
        nearest,d,face=proximity.on_surface(local*1000.)
        return nearest*.001,d*.001,face

    def pose_of(x):
        r=Rotation.from_rotvec(x[3:]).as_matrix()
        # Optimize rotation around the observed centroid, not robot base origin.
        t=center+x[:3]*scale-r@model_center
        return r,t

    def residual(x):
        r,t=pose_of(x)
        local=(points-t)@r
        _,d,_=surface(local)
        return d/scale

    candidates=[]
    for seed in rotation_seeds():
        r=axes@seed@model_axes.T
        initial=np.r_[np.zeros(3),Rotation.from_matrix(r).as_rotvec()]
        fit=least_squares(residual,initial,bounds=(np.r_[np.full(3,-model_radius/scale),np.full(3,-np.inf)],
                                                  np.r_[np.full(3,model_radius/scale),np.full(3,np.inf)]),
                          loss='soft_l1',f_scale=0.001/scale,max_nfev=80)
        r,t=pose_of(fit.x)
        pose=np.eye(4);pose[:3,:3]=r;pose[:3,3]=t
        local=(points-t)@r
        nearest,d,face=surface(local)
        normals=mesh.face_normals[face]@r.T
        # Local point-to-plane Jacobian, rotational columns normalized by size.
        jac=np.column_stack((normals,np.cross(points-center,normals)/scale))
        singular=np.linalg.svd(jac,compute_uv=False)
        rank=int(np.count_nonzero(singular>max(singular[0]*0.02,1e-8)))
        candidate=dict(pose_base_object=pose.tolist(),rmse_m=float(np.sqrt(np.mean(d*d))),
                       p95_error_m=float(np.percentile(d,95)),local_constraint_rank=rank,
                       normalized_jacobian_singular_values=singular.tolist(),optimizer_success=bool(fit.success))
        if all(np.linalg.norm(t-np.asarray(c['pose_base_object'])[:3,3])>0.001 or
               (Rotation.from_matrix(np.asarray(c['pose_base_object'])[:3,:3]).inv()*Rotation.from_matrix(r)).magnitude()>np.deg2rad(5)
               for c in candidates):candidates.append(candidate)
    candidates.sort(key=lambda x:x['rmse_m'])
    best=candidates[0]
    near=[c for c in candidates if c['rmse_m']<=best['rmse_m']+0.0005]
    ambiguous=len(near)>1
    status=('poor_fit' if best['p95_error_m']>0.003 else
            'partial_pose_constraints' if best['local_constraint_rank']<6 else
            'ambiguous_pose_candidates' if ambiguous else 'pose_candidate_needs_validation')
    return dict(common,status=status,point_count=len(points),
                candidate_count=len(candidates),near_best_candidate_count=len(near),
                candidates=candidates[:max_candidates],
                limitations=['只匹配正接触点；未加入未接触空间及完整夹爪非穿透约束',
                             'PCA多起点是启发式，不能保证找到所有全局解',
                             '局部秩受触面离散/边缘影响，不能单独证明可观测或唯一',
                             '稀疏点云的质心不等于CAD原点；对称性及接触覆盖会产生歧义'])


def main():
    parser=argparse.ArgumentParser(description='纯触觉局部点云→已知CAD离线位姿候选，无视觉/机器人控制')
    parser.add_argument('--cloud',type=Path,required=True)
    parser.add_argument('--mesh',type=Path,required=True)
    parser.add_argument('--mesh-scale-m',type=float,required=True,help='CAD每单位对应米数；zhu_pian.obj为0.001')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    try:
        if args.output.exists():raise ValueError('输出已存在')
        cloud=json.loads(args.cloud.read_text())
        points,problem=inspect_cloud(cloud)
        if problem:
            result=dict(schema='visuo-tactile-cad-fit-v1',visual_used=False,executable=False,
                        full_object_pose_available=False,**problem)
        else:
            if not np.isfinite(args.mesh_scale_m) or args.mesh_scale_m<=0:raise ValueError('CAD单位无效')
            mesh=trimesh.load(args.mesh,force='mesh');mesh.apply_scale(args.mesh_scale_m)
            result=fit_cloud(cloud,mesh)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as stream:
            json.dump(result,stream,ensure_ascii=False,allow_nan=False,indent=2);stream.write('\n')
        print('结果：{}；保存至 {}'.format(result['status'],args.output))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        parser.exit(2,'配准失败: {}\n'.format(exc))


if __name__=='__main__':main()
