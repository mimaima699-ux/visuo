#!/usr/bin/env python3
"""Host fusion adapter: pose6d observations + calibrated pad binary contacts."""
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np

from trajectory import transform
from tactile_core import contact_reason, validate_packet
from visuo.geometry import sample_pad_surface, transform_points
from visuo.kinematics import URDFKinematics
from visuo.optimizer import OptimizerConfig, PoseOptimizer, exp_se3


def config_template():
    return dict(schema='visuo-visual-tactile-v1', object_id='zhu_pian', object_verified=False,
                cad_sha256='93ad9b9b55f3701779828abcfe59d10474ccc19e45cd155a1cb83b7837117df1',
                cad_scale_m=0.001, camera=dict(calibrated=False, mounting=None, serial=None,
                frame='color_optical', T_base_camera=None, T_ee_camera=None),
                pads=dict(calibrated=False, urdf=None, flange_link=None,
                finger_joint_names=None, modules={'13':None,'17':None}),
                grasp=dict(calibrated=False, T_object_EE=None, approach_axis_object=None,
                pregrasp_distance_m=0.08),
                policy=dict(max_visual_age_s=0.75, max_inference_s=0.7, min_confidence=0.4,
                min_fitness=0.15, max_rmse_m=0.004, stable_frames=5,
                near_distance_m=0.06, max_blind_s=1.,
                max_translation_jump_m=0.02, max_rotation_jump_deg=15.),
                description='现场核对CAD、彩色光学坐标外参、指垫表面安装及抓取变换；禁止用示例矩阵代替标定')


def camera_pose(packet, robot, cfg):
    camera = cfg['camera']
    if camera.get('calibrated') is not True or not camera.get('serial'):
        raise ValueError('缺少相机彩色光学坐标系外参/序列号')
    if packet.get('camera_serial') != camera['serial'] or packet.get('camera_frame') != camera['frame']:
        raise ValueError('相机序列号或光学坐标系不匹配')
    if camera['mounting'] == 'fixed':
        return transform(camera['T_base_camera'])
    if camera['mounting'] == 'wrist':
        stamp = packet['observation_started_monotonic_s']
        if abs(robot['arm_received_monotonic_s']-stamp) > 0.1:
            raise ValueError('腕部相机需要图像采集时同步机械臂位姿')
        return transform(robot['O_T_EE']) @ transform(camera['T_ee_camera'])
    raise ValueError('相机mounting须为fixed或wrist')


def select_visual(packet, robot, cfg, track_id, now):
    if cfg.get('object_verified') is not True:
        raise ValueError('尚未核对实物与CAD一致')
    if packet.get('schema') != 'visuo-visual-live-v1' or packet.get('status') != 'ready':
        raise ValueError('视觉未就绪')
    if (packet.get('units') != 'm' or packet.get('object_id') != cfg['object_id'] or
        packet.get('cad_sha256') != cfg['cad_sha256'] or packet.get('cad_scale_m') != cfg['cad_scale_m']):
        raise ValueError('视觉CAD坐标/单位/物体不匹配')
    policy = cfg['policy']
    started, finished = packet['observation_started_monotonic_s'], packet['inference_finished_monotonic_s']
    if not np.isfinite([started,finished]).all() or not 0 <= finished-started <= policy['max_inference_s']:
        raise ValueError('视觉推理耗时超限')
    if not -0.05 <= now-started <= policy['max_visual_age_s']:
        raise ValueError('视觉观测过期或非本机时钟')
    instances = [i for i in packet['instances'] if i['track_id'] == track_id]
    if len(instances) != 1 or instances[0].get('valid') is not True:
        raise ValueError('锁定目标丢失/无有效配准，不切换到其他物体')
    item = instances[0]
    quality = [item.get('confidence'),item.get('fitness'),item.get('rmse_m')]
    if any(v is None for v in quality) or not np.isfinite(quality).all():
        raise ValueError('视觉质量字段无效')
    confidence,fitness,rmse = quality
    if not policy['min_confidence'] <= confidence <= 1 or not policy['min_fitness'] <= fitness <= 1 or not 0 <= rmse <= policy['max_rmse_m']:
        raise ValueError('分割或配准质量未达到接入门限')
    return camera_pose(packet,robot,cfg) @ transform(item['T_camera_object'])


def pad_points(robot, tactile, cfg):
    """Paper uses the pad surface, so binary fusion does not require taxel XYZ."""
    info = cfg['pads']
    if info.get('calibrated') is not True:
        raise ValueError('尚无真实指垫表面尺寸/安装标定')
    if set(info['modules']) != {'13','17'}:
        raise ValueError('需模块13/17的指垫安装')
    middle=(tactile['sample_started_monotonic_s']+tactile['sample_finished_monotonic_s'])/2
    if any(abs(robot[k]-middle)>0.15 for k in ('arm_received_monotonic_s','gripper_received_monotonic_s')):
        raise ValueError('触觉与机械臂/手指位姿不同步')
    dq=np.asarray(robot['dq_rad_s'],dtype=float)
    if dq.shape!=(7,) or not np.isfinite(dq).all() or abs(dq).max()>0.01:
        raise ValueError('当前GEN3采样率下先停稳再做融合')
    fingers=np.asarray(robot['finger_positions_m'],dtype=float)
    if fingers.shape!=(2,) or not np.isfinite(fingers).all() or np.any(fingers<0) or np.any(fingers>0.041):
        raise ValueError('手指位置无效')
    kin=URDFKinematics(info['urdf'],info['flange_link'])
    links=kin.forward(dict(zip(info['finger_joint_names'],fingers)))
    flange=transform(robot['O_T_EE']) @ np.linalg.inv(transform(robot['F_T_EE']))
    points=[]
    for key in ('13','17'):
        pad=info['modules'][key]
        width,length=float(pad['width_m']),float(pad['length_m'])
        if not 0.001<=min(width,length)<=max(width,length)<=0.15:
            raise ValueError('指垫尺寸必须为米制实测值')
        local=sample_pad_surface(width,length,spacing=0.001,corner_radius=pad.get('corner_radius_m',0.002))
        pose=flange @ links[pad['link']] @ transform(pad['link_from_pad'])
        points.append(transform_points(pose,local))
    return points


def distance(a,b):
    a,b=transform(a),transform(b)
    translation=float(np.linalg.norm(a[:3,3]-b[:3,3]))
    angle=math.acos(float(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1)))
    return translation,angle


def tactile_rank(optimizer,pose,visual,contacts,pads):
    # Two pads provide at most four scalar factors; optimizer convergence alone
    # cannot establish six independently observed pose components.
    def residual(p):
        _,t,n=optimizer.factor_residuals(p,visual,contacts,pads)
        return np.r_[t,n]
    jac=[]
    for i in range(6):
        step=np.zeros(6);step[i]=1e-5
        jac.append((residual(exp_se3(step)@pose)-residual(exp_se3(-step)@pose))/2e-5)
    return int(np.linalg.matrix_rank(np.asarray(jac).T,tol=1e-6))


class FusionTracker:
    def __init__(self,cfg,sdf=None):
        self.cfg,self.sdf=cfg,sdf
        self.pose,self.visual,self.visual_at=None,None,None
        self.session,self.seq,self.track_id=None,None,None
        self.stable=0

    def update(self,visual,robot,tactile=None,track_id=1,now=None):
        now=time.monotonic() if now is None else now
        policy=self.cfg['policy']
        if visual is not None:
            identity=(visual.get('session_id'),track_id)
            if self.session is not None and identity!=(self.session,self.track_id):
                self.__init__(self.cfg,self.sdf)
                return dict(status='hold_target_session_changed',motion_allowed=False)
        if self.visual_at is not None and now-self.visual_at > policy['max_blind_s']:
            self.stable=0
        accepted=False
        visual_error=None
        try:
            if visual is None: raise ValueError('没有视觉帧')
            candidate=select_visual(visual,robot,self.cfg,track_id,now)
            seq=visual['sequence']
            if type(seq) is not int or seq<1 or not visual.get('session_id'):
                raise ValueError('视觉序号/会话无效')
            if self.seq is not None and seq<self.seq:
                raise ValueError('视觉序号倒退')
            if self.visual is not None:
                shift,angle=distance(self.visual,candidate)
                if shift>policy['max_translation_jump_m'] or angle>math.radians(policy['max_rotation_jump_deg']):
                    self.stable=0
                    raise ValueError('视觉位姿跳变/对称解跳变')
            if seq!=self.seq:
                self.stable+=1
                self.session,self.track_id,self.seq=visual['session_id'],track_id,seq
                self.visual,self.visual_at=candidate,visual['observation_started_monotonic_s']
                accepted=True
                if self.pose is None:self.pose=candidate.copy()
        except (ValueError,KeyError,TypeError) as exc:
            visual_error=str(exc)
        if self.pose is None:
            return dict(status='wait_visual_initialization',motion_allowed=False,reason=visual_error)
        if self.stable<policy['stable_frames']:
            return dict(status='wait_visual_stability',motion_allowed=False,stable_frames=self.stable,reason=visual_error)
        blind=now-self.visual_at
        if blind>policy['max_blind_s']:
            return dict(status='hold_visual_lost',motion_allowed=False,visual_age_s=blind,reason=visual_error)
        near=np.linalg.norm(transform(robot['O_T_EE'])[:3,3]-self.pose[:3,3])<=policy['near_distance_m']
        rank,converged=0,True
        if near and tactile is not None and self.sdf is not None:
            try:
                validate_packet(tactile,now=now)
                reason=contact_reason(tactile)
                if reason and not reason.startswith('contact_modules_'):
                    raise ValueError('触觉力变化超限')
                paired=tactile.get('robot') or robot
                pads=pad_points(paired,tactile,self.cfg)
                contacts=[int(tactile['detection'][k]['contact']) for k in ('13','17')]
                weight=1. if accepted else 0.
                optimizer=PoseOptimizer(self.sdf,OptimizerConfig.real_world(weight_visual=weight))
                result=optimizer.optimize(self.visual,contacts,pads,initial_pose=self.pose)
                shift,angle=distance(self.pose,result.pose)
                if shift>0.005 or angle>math.radians(5):
                    raise ValueError('融合单次修正超过5mm/5度')
                self.pose=result.pose
                rank=tactile_rank(optimizer,self.pose,self.visual,contacts,pads)
                converged=result.converged
                status='visual_tactile' if weight else 'tactile_assisted_hold'
            except (ValueError,RuntimeError,KeyError,TypeError) as exc:
                return dict(status='hold_tactile_invalid',motion_allowed=False,reason=str(exc))
        elif accepted:
            self.pose=self.visual.copy();status='visual_tracking'
        else:
            status='hold_last_visual'
        return dict(schema='visuo-fusion-live-v1',status=status,pose_base_object=self.pose.tolist(),
                    converged=bool(converged),motion_allowed=bool(accepted and converged),
                    visual_session=self.session,track_id=self.track_id,visual_age_s=blind,
                    near=bool(near),tactile_constraint_rank=rank,
                    full_pose_from_tactile=False,requires_stop_before_fusion=True,
                    explanation='使用原Visuo优化器三残差；视觉缺失只做短时估计保持，禁止据此向前运动。')


def grasp_targets(pose,cfg):
    grasp=cfg['grasp']
    if grasp.get('calibrated') is not True:
        raise ValueError('需实测物体到工具抓取变换')
    target=transform(pose)@transform(grasp['T_object_EE'])
    axis=np.asarray(grasp['approach_axis_object'],dtype=float)
    if axis.shape!=(3,) or not np.isfinite(axis).all() or abs(np.linalg.norm(axis)-1)>0.001:
        raise ValueError('接近方向须为物体坐标下的单位向量')
    offset=float(grasp['pregrasp_distance_m'])
    if not 0.02<=offset<=0.15:raise ValueError('预抓取距离范围20–150mm')
    pre=target.copy();pre[:3,3]-=transform(pose)[:3,:3]@axis*offset
    return dict(pregrasp_O_T_EE=pre.tolist(),grasp_O_T_EE=target.tolist(),
                collision_checked=False,executable=False)
