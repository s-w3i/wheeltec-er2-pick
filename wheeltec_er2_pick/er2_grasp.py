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
from .wrist_mask import head_anchor, load_segmenter, supported_mask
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

    def action(self,client,goal, *, allow_plan_failure=False):
        h=complete(self.node,client.send_goal_async(goal),6)
        if not h.accepted:
            raise RuntimeError('MoveIt rejected goal')
        try:
            result=complete(self.node,h.get_result_async(),300)
        except TimeoutError:
            complete(self.node,h.cancel_goal_async(),5)
            raise
        if allow_plan_failure and result.result.error_code.val in (-1, -2, -6):
            return None
        if result.status!=4 or result.result.error_code.val!=1:
            raise RuntimeError(f'MoveIt action failed: {result.result.error_code.val}')

        return result.result

    def joints(self, group, positions, *, plan_only=False):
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
        g.planning_options.plan_only = plan_only
        result = self.action(self.group,g,allow_plan_failure=plan_only)
        if plan_only and result is not None and result.planned_trajectory.joint_trajectory.points:
            return result.planned_trajectory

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



def bag_inspection_plan(aim, yaw, wrist_mount, motion):
    """Plan an upright camera view of the same target independently of the grasp angles."""
    orientations = [(45, 0), (30, 0), (60, 0)]
    orientations.extend((pitch, offset) for offset in (-25, 25, -50, 50) for pitch in (45, 30, 60))
    ik_count = 0
    for pitch, offset in orientations:
        azimuth = yaw + math.radians(offset)
        forward = direction(azimuth, math.radians(pitch))
        right = np.array([math.sin(azimuth), -math.cos(azimuth), 0.])
        for group in ('arm', 'full_robot'):
            for distance in (.348, .38, .42, .46):
                eye = approach_frame(aim - distance * forward, forward, right)
                solution = motion.solve(eye @ wrist_mount, group)
                if not solution:
                    continue
                ik_count += 1
                trajectory = motion.joints(group, solution, plan_only=True)
                if trajectory is not None:
                    print(f'Inspection plan: {group}, {distance:.3f} m, pitch {pitch} deg, '
                          f'azimuth offset {offset:+d} deg, roll 0 deg', flush=True)
                    return eye, trajectory
    raise ValueError(f'No planned bag inspection path across {len(orientations)} directions; '
                     f'{ik_count} collision-checked IK solutions')


def inspect_grasp(target,cams,motion,coarse,support,aperture,context,strategy,segmenter=None):
    angle_deg=number(strategy,'elevation_deg',0,90)
    bag_view='bag' in target.lower()
    side=bag_view or angle_deg<85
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
    # Use optical-center distance; the tool tip has a different origin.
    minimum_standoff=.34
    if bag_view:
        eye, trajectory = bag_inspection_plan(aim, yaw, wrist_mount, motion)
        motion.action(motion.execute, ExecuteTrajectory.Goal(trajectory=trajectory))
    else:
        viewing_direction=forward
        right=-lateral
        rolls=(0,) if side else (0,180,90,-90,45,-45,135,-135)
        for roll in rolls:
            a=math.radians(roll)
            axis=right*math.cos(a)+np.cross(viewing_direction,right)*math.sin(a)
            for observe_group in ('arm','full_robot'):
                for distance in (minimum_standoff+.008,.38,.42,.46):
                    eye=approach_frame(aim-viewing_direction*distance,viewing_direction,axis)
                    solution=motion.solve(eye@wrist_mount,observe_group)
                    if solution:
                        break
                if solution:
                    break
            if solution:
                break
        if not solution:
            raise ValueError('MoveIt found no inspection IK at the tested camera distances and rolls')
        print(f'Inspection IK: {observe_group}, {distance:.3f} m, camera roll {roll} degrees',flush=True)
        motion.joints(observe_group,solution)
    motion.check_pose(optical,eye)
    wrist=cams.capture('gripper_camera')
    standoff=np.linalg.norm(wrist.tf[:3,3]-aim)
    if standoff<minimum_standoff:
        raise ValueError(f"Measured camera-to-target distance {standoff:.3f} m is below the 0.340 m minimum")
    print(f"Wrist inspection at {standoff:.3f} m from the head-estimated target",flush=True)
    context=dict(context)
    context.update({'head_decision':strategy,'wrist_pixel_size_near_target_mm':round(standoff*1000/wrist.k[0,0],2),
                    'wrist_image_width_px':wrist.depth.shape[1],'wrist_image_height_px':wrist.depth.shape[0],
                    'min_support_clearance_mm':2,'usable_tip_insertion_mm':[2,45 if side else 52]})
    if side:
        context['wrist_visible_round_bands_by_height_mm']=width_samples(wrist.cloud(),coarse,support,wrist)
    allowed = None
    selection_view = wrist
    if segmenter is not None:
        from copy import copy
        label, mask, score = segmenter.segment(wrist.image, target)
        allowed = supported_mask(wrist, mask, coarse, support)
        print(f'SAM 3: {label}, score {score:.3f}, {allowed.sum()} depth-supported target pixels', flush=True)
        if not allowed.any():
            raise ValueError('No depth-supported contact pixels inside the SAM 3 target mask')
        selection_view = copy(wrist)
        selection_view.image = wrist.image.copy()
        selection_view.image[allowed] = .6*wrist.image[allowed] + .4*np.array([0,255,150])
        context['instruction'] = 'Choose a load-bearing contact on a green pixel. Green indicates measured depth on the segmented target.'
    handle_points=None
    if 'bag' in target.lower() and 'handle' in target.lower():
        trace=wrist.ask('handle_trace',target,context)
        handle_points=wrist.handle_candidates(trace.get('traces'),coarse)
        if allowed is not None:
            handle_points = [p for p in handle_points if allowed[tuple(wrist.pixel(p))]]
        print(f'Wrist found {len(handle_points)} depth-valid handle candidates',flush=True)
        if not handle_points:
            raise ValueError('No depth-supported points along the visible handle in this wrist view')
    attempts = 3 if allowed is not None else 2
    for trial in range(attempts):
        proposal=(wrist.choose_handle(target,handle_points,context) if handle_points is not None
                  else selection_view.ask('side_wrist' if side else 'wrist',target,context))
        try:
            if allowed is not None and not allowed[tuple(wrist.pixel(proposal.get('point')))]:
                raise ValueError('Selected pixel has no depth-supported SAM 3 target surface')
            return plan_wrist_contact(wrist,proposal,coarse,support,aperture,yaw,angle_deg,
                                      side,lateral,tool,motion)
        except ValueError as exc:
            if trial + 1 == attempts:
                raise
            print(f'Checking wrist point again: {exc}',flush=True)
            context['rejected_wrist_point']={'proposal':proposal,'reason':str(exc)}


def plan_wrist_contact(wrist,proposal,coarse,support,aperture,yaw,angle_deg,side,lateral,tool,motion):
    # Keep ER2's point and insertion. A side pinch can approach the same feature at nearby inclinations.
    elevations=[angle_deg]
    if side:
        elevations.extend(a for offset in (-15,15,-30,30)
                          if 0 <= (a := angle_deg+offset) <= 90)
    failures=[]
    for elevation in elevations:
        forward=direction(yaw,math.radians(elevation))
        if side:
            try:
                center,tip,jaw=side_grasp(wrist,proposal,coarse,support,aperture,forward,lateral)
            except ValueError as exc:
                failures.append(f'{elevation:g} deg: {exc}')
                continue
        else:
            center,angle,insertion=wrist.grasp(proposal,support,aperture)
            jaw=np.array([math.cos(angle),math.sin(angle),0.])
            tip=center+forward*insertion
        if np.linalg.norm(center[:2]-coarse[:2])>.085:
            raise ValueError('Wrist point falls outside the localized target area')
        for group in ('arm','full_robot'):
            for sign in ((1,) if side else (1,-1)):
                grasp=approach_frame(tip-forward*.1358,forward,sign*jaw)@tool
                pre=grasp.copy()
                pre[:3,3]-=forward*.065
                solution=motion.solve(pre,group)
                if solution and motion.solve(grasp,group,seed=solution):
                    print(f"Wrist grasp: {proposal['feature']}, {proposal['insertion_mm']} mm insertion, "
                          f"{elevation:g} deg with {group}",flush=True)
                    return group,solution,side,pre,grasp,center
        failures.append(f'{elevation:g} deg: no paired pregrasp and grasp IK')
    raise ValueError('Selected contact has no clear, reachable approach. '+' / '.join(failures))


def operation(node, target, cams, motion, directory, segmenter=None):
    supervised = node.declare_parameter('supervised', False).value
    opened=motion.states['gripper','open']
    aperture=abs(opened['joint7']-opened['joint8'])
    motion.gripper_preset('open')
    head=cams.capture('head_camera')
    if segmenter is not None:
        label, mask, score = segmenter.segment(head.image, target)
        (directory / 'head.png').write_bytes(png(head.image))
        (directory / 'head_mask.png').write_bytes(png(np.repeat(mask[:, :, None], 3, axis=2).astype(np.uint8)*255))
        anchor, coarse, support = head_anchor(head, mask)
        print(f'SAM 3 head: {label}, score {score:.3f}, anchor {anchor}, base XYZ {coarse.round(3)} m', flush=True)
    else:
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
                target,cams,motion,coarse,support,aperture,context,strategy,segmenter)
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
    print('Closing fingers',flush=True)
    motion.gripper_preset('close')
    lift=grasp.copy()
    lift[2,3]+=.075
    print('Retracting 75 mm vertically with arm',flush=True)
    motion.cartesian(lift,'arm')
    motion.check_pose(TIP,lift)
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
        segmenter = None
        if node.declare_parameter('use_sam3', False).value:
            segmenter = load_segmenter()
            print('SAM 3 head and wrist segmenter ready', flush=True)
        if check_only:
            print('Camera, TF, MoveIt and named pose checks passed.')
            return
        key = os.getenv('GEMINI_API_KEY')
        if not key and sys.stdin.isatty():
            key = getpass.getpass('Gemini API key: ')
        if not key:
            parser.error('set GEMINI_API_KEY before launching pickup')
        cams.ask = recorded_inference(key, directory)
        operation(node, target, cams, motion, directory, segmenter)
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
        if stage == 'strategy' and head_image is None and (directory / 'head.png').is_file():
            head_image = base64.b64encode((directory / 'head.png').read_bytes()).decode()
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
