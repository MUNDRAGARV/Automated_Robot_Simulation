import os
os.environ["NUMPY_EXPERIMENTAL_ARRAY_API"] = "1"
import json
import time
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from .rl_env import WarehouseRLEnv
from .rl_trainer import RLTrainer

PATH = "src/warehouse_sim/config"
class RobotNode(Node):
    def __init__(self, robot_id, layout_cfg):
        super().__init__(f'robot_{robot_id}')
        self.robot_id = robot_id
        self.layout_cfg = layout_cfg

        # Publisher for robot states
        self.pub = self.create_publisher(String, "robot_states", 10)

        # Initialize environment and RL agent
        self.env = WarehouseRLEnv()
        self.agent = RLTrainer()

        self.get_logger().info(f"Robot {robot_id} initialized and ready.")

    def run_episode(self):
        """Run one RL training episode and publish robot positions live."""
        s = self.env.reset()
        total_r = 0.0

        for step in range(self.env.max_steps):
            a = self.agent.act(s)
            s2, r, d, _ = self.env.step(a)
            self.agent.remember(s, a, r, s2, d)
            self.agent.replay()

            s = s2
            total_r += r

            # Publish robot position as JSON
            pos = (self.env.pos * 800).astype(int).tolist()
            msg = {"id": self.robot_id, "pos": pos, "state": "moving"}
            self.pub.publish(String(data=json.dumps(msg)))

            time.sleep(0.1)
            if d:
                break

        self.get_logger().info(f"Robot {self.robot_id} finished episode. Total reward={total_r:.2f}")
        return total_r


def main(args=None):
    rclpy.init(args=args)

    layout_cfg = os.path.join(PATH, "layout.json")

    node = RobotNode(robot_id=0, layout_cfg=layout_cfg)
    try:
        for ep in range(100):
            node.run_episode()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
