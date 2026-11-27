import shlex
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.conditions import IfCondition
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def finished(event, context):
    if event.returncode:
        raise RuntimeError(f'ER2 pickup exited with code {event.returncode}')
    return [EmitEvent(event=Shutdown(reason='ER2 pickup complete'))]


def pick_node(context):
    enabled = IfCondition(LaunchConfiguration('use_sam3')).evaluate(context)
    runtime = Path(__file__).with_name('sam3_runtime.sh')
    prefix = 'bash ' + shlex.quote(str(runtime)) if enabled else None
    return [Node(package='wheeltec_er2_pick', executable='pick', output='screen', prefix=prefix,
             additional_env={'PYTHONUNBUFFERED': '1'}, on_exit=finished,
             parameters=[{'use_sam3': enabled, 'target': ParameterValue(LaunchConfiguration('target'), value_type=str),
                          'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
                          'supervised': ParameterValue(LaunchConfiguration('supervised'), value_type=bool),
                          'check_only': ParameterValue(LaunchConfiguration('check_only'), value_type=bool)}])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('target', default_value='', description='Description of the object to pick'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('use_sam3', default_value=PythonExpression(
            ["'", LaunchConfiguration('use_sim_time'), "'.lower() not in ('true', '1')"]),
            description='Segment the target in head and wrist RGB-D frames'),
        DeclareLaunchArgument('check_only', default_value='false'),
        DeclareLaunchArgument('supervised', default_value='false', description='Require operator approval before closing the gripper'),
        OpaqueFunction(function=pick_node),
    ])
