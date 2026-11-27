"""Remove floating-point overshoot at hard stops from Gazebo encoder feedback."""
from pathlib import Path
from xml.etree import ElementTree as ET

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

root = ET.parse(Path(__file__).resolve().parents[1] / 'description/wheeltec.urdf')
limits = {j.get('name'): (float(l.get('lower')), float(l.get('upper')))
          for j in root.findall('joint') if (l := j.find('limit')) is not None and 'lower' in l.attrib}


class JointFeedback(Node):
    def __init__(self):
        super().__init__('simulation_joint_feedback')
        self.publisher = self.create_publisher(JointState, '/joint_states', 10)
        self.create_subscription(JointState, '/joint_state_broadcaster/joint_states',
                                 self.publish, qos_profile_sensor_data)

    def publish(self, msg):
        for i, name in enumerate(msg.name):
            if name in limits:
                low, high = limits[name]
                value = msg.position[i]
                if low - 1e-7 <= value < low or high < value <= high + 1e-7:
                    msg.position[i] = min(high, max(low, value))
        self.publisher.publish(msg)


if __name__ == '__main__':
    rclpy.init()
    node = JointFeedback()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
