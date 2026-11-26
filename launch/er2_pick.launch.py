from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def finished(event, context):
    if event.returncode:
        raise RuntimeError(f'ER2 pickup exited with code {event.returncode}')
    return [EmitEvent(event=Shutdown(reason='ER2 pickup complete'))]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('target', default_value='', description='Description of the object to pick'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('check_only', default_value='false'),
        DeclareLaunchArgument('supervised', default_value='false', description='Require operator approval before closing and carrying'),
        Node(package='wheeltec_er2_pick', executable='pick', output='screen',
             additional_env={'PYTHONUNBUFFERED': '1'}, on_exit=finished,
             parameters=[{'target': ParameterValue(LaunchConfiguration('target'), value_type=str),
                          'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool),
                          'supervised': ParameterValue(LaunchConfiguration('supervised'), value_type=bool),
                          'check_only': ParameterValue(LaunchConfiguration('check_only'), value_type=bool)}]),
    ])
