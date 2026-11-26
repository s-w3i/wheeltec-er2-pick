"""ROS 2 head-and-wrist pickup using the active Wheeltec MoveIt configuration."""
import math
import os
import sys
import time
import argparse
from pathlib import Path
import tempfile
import getpass
import xml.etree.ElementTree as ET

import numpy as np
import PyKDL
import rclpy
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint
from moveit_msgs.srv import GetCartesianPath, GetPositionIK, GetPlanningScene
from rclpy.action import ActionClient
from std_srvs.srv import SetBool
from .er2_vision import Cameras, png
from .gemini import infer
from rcl_interfaces.srv import GetParameters
from rclpy.utilities import remove_ros_args
from .approach import approach_frame, direction, number, side_grasp, width_samples


def complete(node, future, timeout):
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done():
        raise TimeoutError('MoveIt response timed out')
    return future.result()


def named_states(node):
    client = node.create_client(GetParameters, '/move_group/get_parameters')
    if not client.wait_for_service(timeout_sec=8):
        raise RuntimeError('MoveIt semantic description unavailable')
    request = GetParameters.Request(names=['robot_description_semantic'])
    xml = complete(node, client.call_async(request), 5).values[0].string_value
    states = {(s.get('group'), s.get('name')):
              {j.get('name'): float(j.get('value')) for j in s.findall('joint')}
              for s in ET.fromstring(xml).findall('group_state')}
    # Older robot SRDFs have the two component poses only.
    carry = dict(states['zaxis', 'table_height'], **states['arm', 'all_zero'])
    states.setdefault(('full_robot', 'table_height_all_zero'), carry)
    if states['full_robot', 'table_height_all_zero'] != carry:
        raise ValueError('Carry pose differs from table_height plus all_zero')
    return states

BASE = 'base_footprint'
TIP = 'link6'


def pose(matrix):
    p = Pose()
    p.position.x,p.position.y,p.position.z = map(float,matrix[:3,3])
    q = PyKDL.Rotation(*matrix[:3,:3].flatten()).GetQuaternion()
    p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w = q
    return p


class IncompleteCartesianPath(RuntimeError):
    """MoveIt returned a partial path before execution."""


class Motion:
    def __init__(self,node,cameras):
        self.node,self.cameras = node,cameras
        self.states = named_states(node)
        self.ik = node.create_client(GetPositionIK,'/compute_ik')
        self.scene = node.create_client(GetPlanningScene,'/get_planning_scene')
        self.cart = node.create_client(GetCartesianPath,'/compute_cartesian_path')
        self.group = ActionClient(node,MoveGroup,'/move_action')
        self.execute = ActionClient(node,ExecuteTrajectory,'/execute_trajectory')
        if not all(c.wait_for_service(timeout_sec=8) for c in [self.ik,self.cart,self.scene]) or not all(
                a.wait_for_server(timeout_sec=8) for a in [self.group,self.execute]):
            raise RuntimeError('MoveIt is unavailable')

    def action(self,client,goal):
        h=complete(self.node,client.send_goal_async(goal),6)
        if not h.accepted:
            raise RuntimeError('MoveIt rejected goal')
        try:
            result=complete(self.node,h.get_result_async(),300)
        except TimeoutError:
            complete(self.node,h.cancel_goal_async(),5)
            raise
        if result.status!=4 or result.result.error_code.val!=1:
            raise RuntimeError(f'MoveIt action failed: {result.result.error_code.val}')

    def joints(self, group, positions):
        g=MoveGroup.Goal()
        m=g.request
        m.group_name,m.pipeline_id=group,'ompl'
        m.allowed_planning_time,m.num_planning_attempts=4.,3
        m.max_velocity_scaling_factor = 1.0
        m.max_acceleration_scaling_factor = 1.0
        m.start_state.is_diff=True
        m.goal_constraints=[Constraints(joint_constraints=[
            JointConstraint(joint_name=k,position=float(v),tolerance_above=.00025,tolerance_below=.00025,weight=1.)
            for k,v in positions.items()])]
        g.planning_options.planning_scene_diff.is_diff=True
        g.planning_options.planning_scene_diff.robot_state.is_diff=True
        self.action(self.group,g)

    def joint_positions(self):
        req = GetPlanningScene.Request()
        req.components.components = 2
        js = complete(self.node, self.scene.call_async(req), 5).scene.robot_state.joint_state
        return dict(zip(js.name, js.position))

    def gripper_preset(self,name):
        target=self.states['gripper',name]
        if not math.isclose(target['joint8'],-target['joint7']):
            raise ValueError('Preset conflicts with the deployed joint8 mimic relation')
        print(f'MoveIt gripper/{name}: {target}',flush=True)
        self.joints('gripper',{'joint7':target['joint7']})

    def solve(self,frame,group='arm',seed=None):
        req=GetPositionIK.Request()
        ik=req.ik_request
        ik.group_name,ik.ik_link_name=group,TIP
        ik.pose_stamped.header.frame_id=BASE
        ik.pose_stamped.pose=pose(frame)
        ik.avoid_collisions=True
        ik.robot_state.is_diff=True
        if seed:
            ik.robot_state.joint_state.name=list(seed)
            ik.robot_state.joint_state.position=list(seed.values())
        ik.timeout.nanosec=200000000 if group=='full_robot' else 75000000
        ans=complete(self.node,self.ik.call_async(req),3)
        if ans.error_code.val==1:
            js=ans.solution.joint_state
            names = {f'joint{i}' for i in range(1,7)}
            if group == 'full_robot':
                names.add('Z_link_joint')
            return {k:v for k,v in zip(js.name,js.position) if k in names}
        return None

    def cartesian(self,frame,group):
        req=GetCartesianPath.Request()
        req.header.frame_id=BASE
        req.group_name,req.link_name=group,TIP
        req.start_state.is_diff=True
        req.avoid_collisions=True
        req.max_step=.0025
        req.revolute_jump_threshold=.30
        req.max_velocity_scaling_factor = 1.0
        req.max_acceleration_scaling_factor = 1.0
        req.waypoints=[pose(frame)]
        ans=complete(self.node,self.cart.call_async(req),12)
        if ans.error_code.val!=1:
            raise RuntimeError(f'MoveIt Cartesian planning failed: {ans.error_code.val}')
        if not .99999<=ans.fraction<=1 or not ans.solution.joint_trajectory.points:
            raise IncompleteCartesianPath(f'Incomplete Cartesian trajectory ({ans.fraction:.2%})')
        self.action(self.execute,ExecuteTrajectory.Goal(trajectory=ans.solution))

    def check_pose(self,child,desired,position_tolerance=.008):
        deadline=time.monotonic()+15
        while time.monotonic()<deadline:
            stamp=self.node.get_clock().now()
            observed=self.cameras.tf(BASE,child,stamp)
            error=np.linalg.norm(observed[:3,3]-desired[:3,3])
            cosine=(np.trace(observed[:3,:3].T@desired[:3,:3])-1)/2
            if error<=position_tolerance and math.acos(np.clip(cosine,-1,1))<=.06:
                return
            rclpy.spin_once(self.node,timeout_sec=.04)
        raise RuntimeError(f'{child} failed pose feedback check ({error:.3f} m)')



def inspect_grasp(target,cams,motion,coarse,support,aperture,context,strategy):
    angle_deg=number(strategy,'elevation_deg',0,90)
    side=angle_deg<85
    tilt=math.radians(angle_deg)
    offset=math.radians(number(strategy,'azimuth_offset_deg',-180,180))
    arm=cams.tf(BASE,'arm_base')[:3,3]
    yaw=math.atan2(coarse[1]-arm[1],coarse[0]-arm[0])+offset
    forward=direction(yaw,tilt)
    lateral=np.array([-math.sin(yaw),math.cos(yaw),0.])
    aim=coarse.copy()
    if side:
        aim[2]=support+number(strategy,'contact_height_mm',8,context['top_height_mm'])/1000
    print('Head approach:',strategy['feature'],angle_deg,'degrees below horizontal;',strategy.get('reason',''),flush=True)
    optical='gripper_camera_color_optical_frame'
    wrist_mount=np.linalg.inv(cams.tf(TIP,optical))
    solution=None
    tool=np.linalg.inv(cams.tf(TIP,'gripper_base'))
    camera_mount=cams.tf('gripper_base',optical)
    for observe_group in ('arm','full_robot'):
        if side:
            # Position the hand first. Jaw closure stays horizontal and the mounted camera stays above the palm.
            for stand in (.12,.10,.14,.16):
                hand=approach_frame(aim-forward*(stand+.1358),forward,lateral)
                eye=hand@camera_mount
                target_in_eye=np.linalg.inv(eye)@np.r_[aim,1.]
                if target_in_eye[2]<=0 or max(abs(target_in_eye[:2]/target_in_eye[2]))>.38:
                    continue
                solution=motion.solve(hand@tool,observe_group)
                if solution:
                    break
        else:
            for distance in (.22,.18,.26,.15):
                for roll in (0,180,90,-90,45,-45,135,-135):
                    a=math.radians(roll)
                    right=-lateral
                    eye=approach_frame(aim-forward*distance,forward,right*math.cos(a)+np.cross(forward,right)*math.sin(a))
                    solution=motion.solve(eye@wrist_mount,observe_group)
                    if solution:
                        break
                if solution:
                    break
        if solution:
            break
    if not solution:
        raise ValueError('MoveIt cannot reach an inspection pose along this approach')
    motion.joints(observe_group,solution)
    motion.check_pose(optical,eye)
    wrist=cams.capture('gripper_camera')
    standoff=np.linalg.norm(wrist.tf[:3,3]-aim)
    context=dict(context)
    context.update({'head_decision':strategy,'wrist_pixel_size_near_target_mm':round(standoff*1000/wrist.k[0,0],2),
                    'wrist_image_width_px':wrist.depth.shape[1],'wrist_image_height_px':wrist.depth.shape[0],
                    'min_support_clearance_mm':2,'usable_tip_insertion_mm':[2,45 if side else 52]})
    if side:
        context['wrist_visible_round_bands_by_height_mm']=width_samples(wrist.cloud(),coarse,support,wrist)
    alternatives = []
    for trial in range(2):
        proposal=wrist.ask('side_wrist' if side else 'wrist',target,context)
        try:
            if side:
                center,tip,jaw=side_grasp(wrist,proposal,coarse,support,aperture,forward,lateral)
            else:
                center,angle,insertion=wrist.grasp(proposal,support,aperture)
                jaw=np.array([math.cos(angle),math.sin(angle),0.])
                tip=center+forward*insertion
            if np.linalg.norm(center[:2]-coarse[:2])>.085:
                raise ValueError('Wrist point falls outside the localized target area')
            break
        except ValueError as exc:
            # Give ER2 measured feedback on its own proposed surface point.
            # These hypothetical paths never cause motion or replace the model's decision.
            if (side and proposal.get('mode') == 'round_body'
                    and ('side path' in str(exc) or 'intersect' in str(exc))):
                depth = number(proposal, 'insertion_mm', 2, 45)
                for elevation in dict.fromkeys((angle_deg, angle_deg / 2, angle_deg / 4)):
                    for insertion in (depth, max(2, depth / 2)):
                        try:
                            center, _, _ = side_grasp(
                                wrist, dict(proposal, insertion_mm=insertion), coarse, support, aperture,
                                direction(yaw, math.radians(elevation)), lateral)
                        except ValueError:
                            continue
                        alternatives.append(dict(elevation_deg=elevation, azimuth_offset_deg=math.degrees(offset),
                                                 insertion_mm=insertion, point=proposal['point'],
                                                 contact_height_mm=round((center[2]-support)*1000)))
                        break
            if alternatives:
                context['depth_checked_alternatives_at_this_wrist_point'] = alternatives
            if trial:
                if alternatives:
                    raise ValueError(f'{exc}. Depth-clear alternatives at the observed feature: {alternatives}') from exc
                raise
            print(f'Checking wrist point again: {exc}',flush=True)
            context['rejected_wrist_point']={'proposal':proposal,'reason':str(exc)}
    print('Wrist grasp:',proposal['feature'],proposal['insertion_mm'],'mm insertion',flush=True)
    tool=np.linalg.inv(cams.tf(TIP,'gripper_base'))
    for group in ('arm','full_robot'):
        for sign in ((1,) if side else (1,-1)):
            grasp=approach_frame(tip-forward*.1358,forward,sign*jaw)@tool
            pre=grasp.copy()
            pre[:3,3]-=forward*.065
            solution=motion.solve(pre,group)
            if solution and motion.solve(grasp,group,seed=solution):
                break
        else:
            continue
        break
    else:
        raise ValueError(f'MoveIt cannot reach the pregrasp and grasp at {angle_deg:g} degrees, '
                         f'{(center[2]-support)*1000:.0f} mm contact height and {proposal["insertion_mm"]} mm insertion')
    return group,solution,side,pre,grasp,center


def operation(node, target, cams, motion, directory):
    supervised = node.declare_parameter('supervised', False).value
    opened=motion.states['gripper','open']
    aperture=abs(opened['joint7']-opened['joint8'])
    motion.gripper_preset('open')
    head=cams.capture('head_camera')
    feedback={}
    for attempt in range(3):
        anchor=head.ask('head',target,feedback)['point']
        try:
            coarse=head.point(*head.pixel(anchor),thin=True)
            support=head.support_height(coarse)
            if coarse[2]<=support+.006:
                raise ValueError('Head anchor sees the table; point on a solid part of the target')
            break
        except ValueError as exc:
            if attempt==2:
                raise
            feedback={'rejected_anchor':anchor,'reason':str(exc)}
    cloud=head.cloud()
    nearby=cloud[np.linalg.norm(cloud[:,:2]-coarse[:2],axis=1)<.08]
    top=max(coarse[2],np.percentile(nearby[:,2],99.5))
    shoulder=cams.tf(BASE,'link2')[:3,3]
    reach=sum(np.linalg.norm(cams.tf(a,b)[:3,3]) for a,b in [('link2','link3'),('link3','link4')])
    wrist_to_tip=np.linalg.norm(cams.tf('link5',TIP)[:3,3])+.1358
    rejections=[]
    context={'open_jaw_span_mm':round(aperture*1000),'top_height_mm':round((top-support)*1000),
             'horizontal_shoulder_to_target_mm':round(1000*np.linalg.norm(coarse[:2]-shoulder[:2])),
             'shoulder_to_wrist_joint_max_mm':round(reach*1000),'wrist_joint_to_fingertip_mm':round(wrist_to_tip*1000),
             'anchor_height_mm':round((coarse[2]-support)*1000),
             'observable_round_widths_mm_by_height_mm':width_samples(cloud,coarse,support),
             'previous_attempts':rejections}
    for attempt in range(3):
        strategy=head.ask('strategy',target,context,mark=anchor)
        try:
            group,solution,side,pre,grasp,center=inspect_grasp(
                target,cams,motion,coarse,support,aperture,context,strategy)
            break
        except ValueError as exc:
            print(f'Grasp proposal rejected: {exc}',flush=True)
            if attempt==2:
                raise
            rejections.append({'proposal':strategy,'feedback':str(exc)})
    print('Moving to pregrasp with',group,flush=True)
    current=cams.tf(BASE,TIP)
    aligned=np.trace(current[:3,:3].T@pre[:3,:3]) >= 1+2*math.cos(.06)
    if side and aligned:
        try:
            motion.cartesian(pre,group)
        except IncompleteCartesianPath as exc:
            print(f'Pregrasp: {exc}. Planning to the same pose in joint space.',flush=True)
            motion.joints(group,solution)
    else:
        motion.joints(group,solution)
    motion.check_pose(TIP,pre)
    print('Advancing along selected approach on a straight MoveIt path',flush=True)
    motion.cartesian(grasp,group)
    motion.check_pose(TIP,grasp,.004)
    (directory / 'before_close.png').write_bytes(png(cams.capture('gripper_camera').image))
    if supervised:
        confirm(node, directory / 'before_close.png', 'confirm_grasp')
    print('Closing fingers and testing retention',flush=True)
    motion.gripper_preset('close')
    lift=grasp.copy()
    lift[2,3]+=.075
    z = motion.joint_positions()['Z_link_joint']
    if z+.075 <= .493:
        motion.joints('zaxis',{'Z_link_joint':z+.075})
    else:
        motion.cartesian(lift,group)
    motion.check_pose(TIP,lift)
    lifted = cams.capture('head_camera')
    if supervised:
        (directory / 'after_lift.png').write_bytes(png(lifted.image))
        confirm(node, directory / 'after_lift.png', 'confirm_hold')
    else:
        # recorded_inference saves this fresh view and the model's decision.
        (directory / 'wrist_after_lift.png').write_bytes(png(cams.capture('gripper_camera').image))
        lifted.ask('after_lift', target)
    carry = motion.states['full_robot','table_height_all_zero']
    print('Moving to full_robot/table_height_all_zero',flush=True)
    motion.joints('full_robot', carry)
    # The planning scene can publish the final joint sample after the action result.
    deadline = time.monotonic() + 8
    while True:
        actual = motion.joint_positions()
        errors = {j: round(actual[j] - value, 6) for j, value in carry.items()
                  if abs(actual[j] - value) > .005}
        if not errors:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f'Carry pose joint feedback outside tolerance: {errors}')
        rclpy.spin_once(node, timeout_sec=.1)
    print('Reached full_robot/table_height_all_zero',flush=True)


def confirm(node, path, service_name):
    """Offer a one-shot operator decision only after a fresh view is available."""
    decision = None

    def receive(request, response):
        nonlocal decision
        decision = request.data
        response.success = True
        response.message = 'Continuing pickup' if decision else 'Stopping at current pose'
        return response

    service = node.create_service(SetBool, '~/' + service_name, receive)
    print(f'Camera view: {path}. Awaiting {service.service_name}', flush=True)
    try:
        while rclpy.ok() and decision is None:
            rclpy.spin_once(node, timeout_sec=.2)
        if decision is not True:
            raise RuntimeError('Pickup stopped before the next motion')
    finally:
        node.destroy_service(service)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', nargs='?', help='object description, e.g. "red soda can"')
    parser.add_argument('--check', action='store_true', help='check cameras, TF and MoveIt without motion')
    parser.add_argument('--record', type=Path, help='new directory for images and ER2 decisions')
    args = parser.parse_args(remove_ros_args(args=argv)[1:])
    rclpy.init(args=argv)
    node = rclpy.create_node('wheeltec_er2_pick')
    try:
        target = args.target or node.declare_parameter('target', '').value
        check_only = args.check or node.declare_parameter('check_only', False).value
        if not check_only and not target.strip():
            parser.error('provide a target or use --check')
        directory = args.record
        if directory:
            directory.mkdir(parents=True, exist_ok=False)
        else:
            directory = Path(tempfile.mkdtemp(prefix='er2-pick-'))
        print(f'Camera record: {directory}', flush=True)
        cams = Cameras(node)
        motion = Motion(node, cams)
        joints = motion.joint_positions()
        for joint in motion.states['full_robot','table_height_all_zero'].keys() | {'joint7'}:
            if joint not in joints or not math.isfinite(joints[joint]):
                raise RuntimeError(f'Missing joint feedback for {joint}')
        for camera in ('head_camera', 'gripper_camera'):
            view = cams.capture(camera)
            if not len(view.cloud()):
                raise RuntimeError(f'{camera} has no measured depth')
            print(f'{camera}: fresh RGB-D {view.depth.shape[::-1]}, TF available', flush=True)
            if check_only:
                (directory / (camera + '.png')).write_bytes(png(view.image))
        for frame in ('arm_base', 'link2', 'link3', 'link4', 'link5', TIP, 'gripper_base',
                      'gripper_camera_color_optical_frame'):
            cams.tf(BASE, frame)
        if check_only:
            print('Camera, TF, MoveIt and named pose checks passed.')
            return
        key = os.getenv('GEMINI_API_KEY')
        if not key and sys.stdin.isatty():
            key = getpass.getpass('Gemini API key: ')
        if not key:
            parser.error('set GEMINI_API_KEY before launching pickup')
        cams.ask = recorded_inference(key, directory)
        operation(node, target, cams, motion, directory)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def recorded_inference(key, directory):
    import base64
    import json
    head_image = None
    counts = {}

    def ask(stage, target, image, context):
        nonlocal head_image
        counts[stage] = counts.get(stage, 0) + 1
        name = stage if counts[stage] == 1 else f'{stage}-{counts[stage]}'
        (directory / (name + '.png')).write_bytes(image)
        encoded = base64.b64encode(image).decode()
        if stage == 'after_lift':
            wrist_pair = [base64.b64encode((directory / name).read_bytes()).decode()
                          for name in ('before_close.png', 'wrist_after_lift.png')]
            reply = infer(stage, target, encoded, key, context, head_image, wrist_pair=wrist_pair)
        else:
            reply = infer(stage, target, encoded, key, context, head_image)
        if stage == 'head':
            head_image = encoded
        (directory / (name + '.json')).write_text(json.dumps(reply, indent=2))
        print(stage, reply, flush=True)
        return reply
    return ask
