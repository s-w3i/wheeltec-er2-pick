"""Plan a deployed SRDF named target, optionally executing it in the isolated simulator."""
import argparse
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import rclpy
from action_msgs.msg import GoalStatus
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import Constraints, JointConstraint
from moveit_msgs.srv import GetPlanningScene
from rclpy.action import ActionClient

SRDF = Path(__file__).resolve().parents[1]/'config/wheeltec_robot.srdf'


def complete(node, future, timeout):
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done():
        raise TimeoutError('MoveIt response timed out')
    return future.result()


def named_states():
    return {(s.get('group'),s.get('name')): {j.get('name'):float(j.get('value')) for j in s.findall('joint')}
            for s in ET.parse(SRDF).findall('group_state')}


def main():
    states = named_states()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',nargs='?')
    parser.add_argument('pose',nargs='?')
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    if args.group is None and args.pose is None:
        for group, pose in states:
            print(group, pose)
        return
    if (args.group,args.pose) not in states:
        parser.error('Unknown group/pose pair. Run without arguments to list the presets.')
    if os.environ.get('ROS_DOMAIN_ID') != '73' or os.environ.get('GZ_PARTITION') != 'wheeltec_tabletop_sim':
        raise RuntimeError('Run this command inside the tabletop simulation container')
    rclpy.init()
    node=rclpy.create_node('tabletop_named_pose')
    try:
        client=node.create_client(GetPlanningScene,'/get_planning_scene')
        if not client.wait_for_service(timeout_sec=12):
            raise RuntimeError('MoveIt planning scene unavailable')
        scene=GetPlanningScene.Request()
        scene.components.components=2
        targets=states[args.group,args.pose]
        # The right finger is a URDF mimic. Its end position is verified from feedback below.
        constraints=Constraints()
        for joint,value in targets.items():
            if joint=='joint8':
                continue
            constraints.joint_constraints.append(JointConstraint(
                joint_name=joint,position=value,tolerance_above=.001,tolerance_below=.001,weight=1.))
        goal=MoveGroup.Goal()
        m=goal.request
        m.group_name=args.group
        m.pipeline_id='ompl'
        m.allowed_planning_time=5.
        m.num_planning_attempts=4
        m.max_velocity_scaling_factor = 1.0
        m.max_acceleration_scaling_factor = 1.0
        m.start_state.is_diff=True
        m.goal_constraints=[constraints]
        goal.planning_options.plan_only=not args.execute
        goal.planning_options.planning_scene_diff.is_diff=True
        goal.planning_options.planning_scene_diff.robot_state.is_diff=True
        ac=ActionClient(node,MoveGroup,'/move_action')
        if not ac.wait_for_server(timeout_sec=10):
            raise RuntimeError('MoveGroup action unavailable')
        handle=complete(node,ac.send_goal_async(goal),5)
        if not handle.accepted:
            raise RuntimeError('MoveGroup rejected the goal')
        result=complete(node,handle.get_result_async(),160)
        if result.status!=GoalStatus.STATUS_SUCCEEDED or result.result.error_code.val!=1:
            raise RuntimeError(f'MoveIt result {result.result.error_code.val}, action status {result.status}')
        print(f'{args.group}/{args.pose}: '+('executed' if args.execute else 'planned'))
        if args.execute:
            deadline=time.monotonic()+4
            while time.monotonic()<deadline:
                js=complete(node,client.call_async(scene),3).scene.robot_state.joint_state
                actual=dict(zip(js.name,js.position))
                if all(k in actual and abs(actual[k]-v)<.005 for k,v in targets.items()):
                    print('Confirmed by joint feedback:',{k:round(actual[k],5) for k in targets})
                    return
                time.sleep(.1)
            raise RuntimeError('Final joint feedback did not match named target')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__=='__main__':
    main()
