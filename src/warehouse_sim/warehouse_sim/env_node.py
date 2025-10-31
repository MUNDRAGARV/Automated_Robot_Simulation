import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
import random

class EnvNode(Node):
    def __init__(self):
        super().__init__("env_node")
        self.publisher_ = self.create_publisher(String, 'machines_state', 10)
        self.timer = self.create_timer(2.0, self.publish_environment)

        self.machines = [{"id": i, "x": random.randint(100, 700), "y": random.randint(100, 400)} for i in range(4)]
        self.home = {"x": 400, "y": 500}
        self.get_logger().info("Environment Node started, publishing machine states.")

    def publish_environment(self):
        msg = String()
        msg.data = json.dumps({"machines": self.machines, "home": self.home})
        self.publisher_.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = EnvNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
