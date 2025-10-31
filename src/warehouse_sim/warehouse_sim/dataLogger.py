import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import csv
import json
import os
from datetime import datetime


class DataLoggerNode(Node):
    """
    Logs all robot state messages into a timestamped CSV file.
    Subscribes to: /robot_states (std_msgs/String)
    """

    def __init__(self):
        super().__init__("data_logger")

        # Make logs folder
        self.log_dir = os.path.join(os.getcwd(), "logs")
        os.makedirs(self.log_dir, exist_ok=True)

        # File name with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.file_path = os.path.join(self.log_dir, f"robot_states_{timestamp}.csv")

        # Open CSV
        self.csv_file = open(self.file_path, "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(["time", "robot_id", "x", "y", "state", "target_x", "target_y"])

        # ROS subscriber
        self.subscription = self.create_subscription(
            String,
            "robot_states",
            self.listener_callback,
            10
        )

        self.get_logger().info(f"✅ DataLoggerNode started. Logging to {self.file_path}")

    def listener_callback(self, msg):
        try:
            data = json.loads(msg.data)
            robot_id = data.get("id", -1)
            pos = data.get("pos", [None, None])
            state = data.get("state", "unknown")
            target = data.get("target", [None, None])
            t = self.get_clock().now().to_msg().sec

            self.writer.writerow([t, robot_id, pos[0], pos[1], state,
                                  target[0] if target else None,
                                  target[1] if target else None])
            self.csv_file.flush()
        except Exception as e:
            self.get_logger().error(f"Error logging data: {e}")

    def destroy_node(self):
        self.csv_file.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = DataLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


# if __name__ == "__main__":
#     main()
# import rclpy
# from rclpy.node import Node
# from std_msgs.msg import String
# import csv, json, os, datetime

# class DataLogger(Node):
#     def __init__(self):
#         super().__init__('dataLogger')
#         os.makedirs('logs', exist_ok=True)
#         self.filepath = os.path.join('logs', f'robot_states_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
#         self.file = open(self.filepath, 'w', newline='')
#         self.writer = csv.writer(self.file)
#         self.writer.writerow(['time', 'id', 'x', 'y', 'tx', 'ty'])
#         self.sub = self.create_subscription(String, 'robot_states', self.cb, 10)
#         self.get_logger().info(f"DataLogger writing to {self.filepath}")

#     def cb(self, msg):
#         data = json.loads(msg.data)
#         self.writer.writerow([
#             self.get_clock().now().nanoseconds * 1e-9,
#             data['id'],
#             data['pos'][0], data['pos'][1],
#             data['target'][0], data['target'][1]
#         ])

# def main(args=None):
#     rclpy.init(args=args)
#     node = DataLogger()
#     try:
#         rclpy.spin(node)
#     except KeyboardInterrupt:
#         pass
#     finally:
#         node.file.close()
#         node.destroy_node()
#         rclpy.shutdown()
