"""Wait for Gazebo physics to advance before initializing the trajectory controllers."""
import os
import time
import rclpy
from builtin_interfaces.msg import Time
from rosgraph_msgs.msg import Clock
from rclpy.qos import qos_profile_sensor_data
from controller_manager_msgs.srv import ListHardwareInterfaces

rclpy.init()
node = rclpy.create_node('wait_for_gazebo_control')
hardware = node.create_client(ListHardwareInterfaces, '/controller_manager/list_hardware_interfaces')
clock = Time()
def tick(message):
    global clock
    clock = message.clock

node.create_subscription(Clock, '/clock', tick, qos_profile_sensor_data)
deadline = time.monotonic() + 120
ready = False
while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=.2)
    if clock.sec < 2 or not hardware.service_is_ready():
        continue
    future = hardware.call_async(ListHardwareInterfaces.Request())
    rclpy.spin_until_future_complete(node, future, timeout_sec=2)
    if future.done() and any(i.name == 'joint1/position' and i.is_available for i in future.result().command_interfaces):
        ready = True
        break
node.destroy_node()
rclpy.shutdown()
if not ready:
    raise RuntimeError('Gazebo control interfaces did not become ready within 120 seconds')
os.execvp('ros2', ['ros2', 'run', 'controller_manager', 'spawner', 'joint_state_broadcaster',
                  'arm_controller', 'gripper_controller', 'zaxis_controller', 'parked_joints_controller',
                  '--controller-manager-timeout', '60', '--service-call-timeout', '45'])
