from pathlib import Path
import tempfile
import os
import xml.etree.ElementTree as ET
import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

ROOT = Path(__file__).resolve().parents[1]


def generate_launch_description():
    model = (ROOT / 'description/wheeltec.urdf').read_text().replace('@SIM_ROOT@', str(ROOT))
    semantic = (ROOT / 'config/wheeltec_robot.srdf').read_text()
    robot = {'robot_description': ParameterValue(model, value_type=str)}
    # A fixed connection to Gazebo's world keeps the mobile chassis parked.
    gz_model = ET.fromstring(model)
    # Bullet's triangle-mesh contact margin is 10 mm per finger. Use CAD-sized
    # pad sections in physics so the simulated 70 mm aperture is usable.
    for name in ('link7','link8'):
        finger = gz_model.find(f"link[@name='{name}']")
        finger.remove(finger.find('collision'))
        sections=yaml.safe_load((ROOT/'config/finger_sections.yaml').read_text())
        for index, (near, far, width, inner, outer) in enumerate(sections):
            pad = ET.SubElement(finger,'collision',name=f'{name}_pad_{index}')
            ET.SubElement(pad,'origin',xyz=f'0 {-(near+far)/2} {(inner+outer)/2}')
            ET.SubElement(ET.SubElement(pad,'geometry'),'box',size=f'{width} {far-near} {outer-inner}')
    ET.SubElement(gz_model, 'link', name='world')
    anchor = ET.SubElement(gz_model, 'joint', name='parking_fixture', type='fixed')
    ET.SubElement(anchor, 'parent', link='world')
    ET.SubElement(anchor, 'child', link='base_footprint')
    ET.SubElement(anchor, 'origin', xyz='0 0 0.03', rpy='0 0 0')
    with tempfile.NamedTemporaryFile('w', suffix='.urdf', delete=False) as f:
        f.write(ET.tostring(gz_model, encoding='unicode'))
        spawn_file = f.name

    params = yaml.safe_load((ROOT / 'config/deployed_moveit.yaml').read_text())
    params.update(robot)
    params.update({
        'use_sim_time': True,
        'robot_description_semantic': ParameterValue(semantic, value_type=str),
        'planning_pipelines': ['ompl'], 'default_planning_pipeline': 'ompl',
        'ompl.planning_plugins': ['ompl_interface/OMPLPlanner'],
        'ompl.request_adapters': ['default_planning_request_adapters/ResolveConstraintFrames',
                                  'default_planning_request_adapters/ValidateWorkspaceBounds',
                                  'default_planning_request_adapters/CheckStartStateBounds',
                                  'default_planning_request_adapters/CheckStartStateCollision'],
        'ompl.response_adapters': ['default_planning_response_adapters/AddTimeOptimalParameterization',
                                   'default_planning_response_adapters/ValidateSolution',
                                   'default_planning_response_adapters/DisplayMotionPath'],
        'ompl.planner_configs.RRTConnectkConfigDefault.type': 'geometric::RRTConnect',
        'moveit_controller_manager': 'moveit_simple_controller_manager/MoveItSimpleControllerManager',
        'moveit_manage_controllers': False, 'allow_trajectory_execution': True,
        'publish_robot_description_semantic': True,
        'publish_planning_scene': True, 'publish_geometry_updates': True,
        'publish_state_updates': True, 'publish_transforms_updates': True,
        'trajectory_execution.allowed_start_tolerance': .015,
        'sensors': ['disabled_perception'], 'disabled_perception.sensor_plugin': '~disabled',
    })
    for group in ['arm','full_robot','gripper','zaxis']:
        params[f'ompl.{group}.planner_configs'] = ['RRTConnectkConfigDefault']
    timed = {'use_sim_time': True}
    gui = LaunchConfiguration('gui')
    world = str(ROOT / 'worlds/tabletop.sdf')
    if os.environ.get('TABLETOP_SMALL_CUP') == '0':
        scene=ET.parse(world)
        scene.find(".//include/uri[.='model://noodles_mini']").text = 'model://noodles'
        with tempfile.NamedTemporaryFile('wb',suffix='.sdf',delete=False) as full_size_scene:
            scene.write(full_size_scene,encoding='utf-8')
            world=full_size_scene.name
    server = ['gz', 'sim', '-s', '-r']
    bridges = ['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock']
    remaps = []
    for camera in ('head_camera', 'gripper_camera'):
        for name, ros_name, ros_type, gz_type in [
                ('image','color/image_raw','sensor_msgs/msg/Image','gz.msgs.Image'),
                ('depth_image','depth/image_raw','sensor_msgs/msg/Image','gz.msgs.Image'),
                ('camera_info','color/camera_info','sensor_msgs/msg/CameraInfo','gz.msgs.CameraInfo')]:
            topic = f'/{camera}/{name}'
            bridges.append(f'{topic}@{ros_type}[{gz_type}')
            remaps.append((topic, f'/{camera}/{ros_name}'))
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', str(ROOT / 'models')),
        ExecuteProcess(cmd=server+[world], condition=IfCondition(gui), output='screen'),
        ExecuteProcess(cmd=server+['--headless-rendering',world], condition=UnlessCondition(gui), output='screen'),
        ExecuteProcess(cmd=['gz','sim','-g','--gui-config',str(ROOT/'config/gazebo.config')], condition=IfCondition(gui), output='screen'),
        Node(package='robot_state_publisher', executable='robot_state_publisher', parameters=[robot,timed]),
        Node(package='tf2_ros', executable='static_transform_publisher',
             arguments=['--z','.03','--frame-id','world','--child-frame-id','base_footprint'],parameters=[timed]),
        Node(package='ros_gz_bridge', executable='parameter_bridge', arguments=bridges, remappings=remaps,parameters=[timed]),
        Node(package='ros_gz_sim', executable='create', arguments=['-world','tabletop','-name','wheeltec_robot','-file',spawn_file],output='screen'),
        ExecuteProcess(cmd=['python3',str(ROOT/'scripts/start_controllers.py')],output='screen'),
        ExecuteProcess(cmd=['python3',str(ROOT/'scripts/joint_feedback.py')],output='screen'),
        Node(package='moveit_ros_move_group',executable='move_group',parameters=[params],output='screen'),
        Node(package='rviz2',executable='rviz2',arguments=['-d',str(ROOT/'config/tabletop.rviz')],
             parameters=[params], condition=IfCondition(LaunchConfiguration('rviz')),output='screen'),
    ])
