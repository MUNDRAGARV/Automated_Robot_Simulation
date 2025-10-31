import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import json
import random
import time

class Scheduler(Node):
    """
    Scheduler for warehouse robots:
    - Publishes robot task assignments to /task_assignments.
    - Publishes machine states to /machine_states.
    Machines transition from idle → busy → ready over time.
    """
    def __init__(self, num_robots=4, num_machines=6):
        super().__init__('scheduler_node')
        self.num_robots = num_robots
        self.num_machines = num_machines

        # Publishers
        self.task_pub = self.create_publisher(String, 'task_assignments', 10)
        self.machine_pub = self.create_publisher(String, 'machine_states', 10)

        # Timers
        self.task_timer = self.create_timer(5.0, self.assign_task)
        self.machine_timer = self.create_timer(3.0, self.update_machines)

        # Machine states
        self.machines = {}
        for i in range(self.num_machines):
            x = random.randint(100, 900)
            y = random.randint(100, 500)
            self.machines[i] = {
                "id": i,
                "pos": [x, y],
                "status": "idle",
                "timer": random.uniform(2, 8)
            }

        self.get_logger().info(f"Scheduler started with {num_robots} robots and {num_machines} machines")

    # ---------------- Task Assignment ---------------- #
    def assign_task(self):
        robot_id = random.randint(0, self.num_robots - 1)

        # pick a machine that is idle or ready
        available = [m for m in self.machines.values() if m["status"] in ["idle", "ready"]]
        if not available:
            self.get_logger().warn("No available machine to assign right now.")
            return

        machine = random.choice(available)
        target = machine["pos"]

        msg = String()
        msg.data = json.dumps({"robot_id": robot_id, "target": target})
        self.task_pub.publish(msg)

        # mark machine as busy
        machine["status"] = "busy"
        machine["timer"] = random.uniform(5, 10)

        self.get_logger().info(f"Assigned robot {robot_id} -> machine {machine['id']} @ {target}")

    # ---------------- Machine State Update ---------------- #
    def update_machines(self):
        for mid, m in self.machines.items():
            m["timer"] -= 1.0
            if m["timer"] <= 0:
                if m["status"] == "busy":
                    m["status"] = "ready"
                    m["timer"] = random.uniform(4, 8)
                elif m["status"] == "ready":
                    m["status"] = "idle"
                    m["timer"] = random.uniform(6, 12)
                elif m["status"] == "idle":
                    m["timer"] = random.uniform(5, 10)

            msg = String()
            msg.data = json.dumps({
                "id": mid,
                "pos": m["pos"],
                "status": m["status"]
            })
            self.machine_pub.publish(msg)

    # ---------------- Run ---------------- #
    def run(self):
        self.get_logger().info("Scheduler running...")
        rclpy.spin(self)


def main(args=None):
    rclpy.init(args=args)
    node = Scheduler(num_robots=4, num_machines=6)
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()

