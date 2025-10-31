# warehouse_viewer.py
import pygame
import json
import os
import random
import math
import time
import threading

# ROS imports
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

# Gym (for the env wrapper)
import gym
from gym import spaces
import numpy as np

# Local path planner (A*), must be in same package
from path_planner import PathPlanner

# Path to layout (adjust if your config path differs)
LAYOUT_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "layout.json")
# fallback if that path not found:
if not os.path.exists(LAYOUT_PATH):
    LAYOUT_PATH = None

# Colors
COLORS = {
    "background": (245, 245, 245),
    "shelf": (139, 69, 19),
    "item": (0, 255, 255),
    "delivery": (128, 128, 128),
    "text": (0, 0, 0),
}

class WarehouseSim:
    """
    Core simulation (no ROS). Keeps layout, robots, machines, path planner, and update logic.
    """
    def __init__(self, num_robots=4, num_machines=12, layout_path=LAYOUT_PATH):
        # load layout if exists
        self.layout = {}
        if layout_path and os.path.exists(layout_path):
            try:
                with open(layout_path, "r") as f:
                    self.layout = json.load(f)
            except Exception:
                self.layout = {}
        # defaults
        self.cell = self.layout.get("grid", 40)
        self.width = self.layout.get("width", 1000)
        self.height = self.layout.get("height", 600)
        self.robot_speed = self.layout.get("robot_speed", 2.0)
        self.wait_time = self.layout.get("wait_time", 1.5)

        # ensure lists
        self.layout.setdefault("shelves", [])
        self.layout.setdefault("delivery_zones", [])
        self.layout.setdefault("items", [])
        self.layout.setdefault("robots", [])

        # create robots if missing
        if not self.layout["robots"]:
            for i in range(num_robots):
                x = 50 + i * (self.cell * 2)
                y = self.height - self.cell - 20
                self.layout["robots"].append({
                    "id": i,
                    "x": float(x),
                    "y": float(y),
                    "home_x": float(x),
                    "home_y": float(y),
                    "color": (220,20,60) if i==0 else (34,139,34) if i==1 else (30,144,255) if i==2 else (255,140,0),
                    "state": "idle",
                    "path": [],
                    "wait_timer": 0,
                    "target": None
                })

        # machines
        if "machines" not in self.layout or len(self.layout["machines"]) == 0:
            self.layout["machines"] = self._generate_machines(num_machines)

        # occupancy and planner
        self.occupancy = self.build_occupancy()
        self.path_planner = PathPlanner(self.occupancy, self.cell)

        # command interface: external commands (from RL) stored here per robot
        # commands: {robot_id: {"vx": float, "vy": float, "ts": timestamp}}
        self.commands = {}

        # lock for thread-safety if using multi-threaded ROS callbacks
        self.lock = threading.Lock()

    def _generate_machines(self, n):
        machines = []
        attempts = 0
        while len(machines) < n and attempts < 2000:
            attempts += 1
            gx = random.randint(2, (self.width // self.cell) - 3)
            gy = random.randint(2, (self.height // self.cell) - 3)
            px, py = gx * self.cell, gy * self.cell
            collision = False
            for s in self.layout["shelves"] + self.layout["delivery_zones"]:
                sx, sy, sw, sh = s["x"], s["y"], s["w"], s["h"]
                if px + self.cell > sx and px < sx + sw and py + self.cell > sy and py < sy + sh:
                    collision = True
                    break
            for r in self.layout.get("robots", []):
                if math.hypot(r["x"] - px, r["y"] - py) < self.cell * 2:
                    collision = True
                    break
            if not collision:
                machines.append({"id": len(machines), "pos": [px + self.cell//2, py + self.cell//2], "status": "idle"})
        return machines

    def build_occupancy(self):
        gw = self.width // self.cell
        gh = self.height // self.cell
        occ = [[0 for _ in range(gw)] for _ in range(gh)]
        def mark_rect(r):
            x0 = max(0, r["x"] // self.cell)
            y0 = max(0, r["y"] // self.cell)
            x1 = min(gw-1, (r["x"] + r["w"]) // self.cell)
            y1 = min(gh-1, (r["y"] + r["h"]) // self.cell)
            for yy in range(y0, y1+1):
                for xx in range(x0, x1+1):
                    occ[yy][xx] = 1
        for s in self.layout["shelves"]:
            mark_rect(s)
        for d in self.layout["delivery_zones"]:
            mark_rect(d)
        return occ

    def set_command(self, robot_id, vx, vy):
        with self.lock:
            self.commands[int(robot_id)] = {"vx": float(vx), "vy": float(vy), "ts": time.time()}

    def clear_stale_commands(self, horizon=0.5):
        # remove commands older than horizon seconds
        now = time.time()
        with self.lock:
            stale = [rid for rid,c in self.commands.items() if now - c["ts"] > horizon]
            for rid in stale:
                del self.commands[rid]

    def update(self, dt=1.0/30.0):
        """
        Advance the simulation by one tick (dt seconds). dt is abstract; we use robot_speed in px/tick.
        If external command exists for a robot, apply it (vx,vy as px per tick).
        Otherwise use path-following state machine.
        """
        self.clear_stale_commands(horizon=0.6)
        for robot in self.layout["robots"]:
            rid = int(robot["id"])
            cmd = None
            with self.lock:
                cmd = self.commands.get(rid, None)

            if cmd:
                # apply external velocity directly
                vx, vy = cmd["vx"], cmd["vy"]
                robot["x"] += vx * dt
                robot["y"] += vy * dt
                # keep in bounds
                robot["x"] = float(max(0, min(robot["x"], self.width - self.cell)))
                robot["y"] = float(max(0, min(robot["y"], self.height - self.cell)))
                robot["state"] = "moving (cmd)"
                continue

            # otherwise internal state machine
            state = robot.get("state", "idle")
            if state == "idle":
                # assign nearest idle machine
                idle = [m for m in self.layout["machines"] if m["status"] == "idle"]
                if idle:
                    rx, ry = robot["x"] + self.cell//2, robot["y"] + self.cell//2
                    m = min(idle, key=lambda mm: math.hypot(mm["pos"][0]-rx, mm["pos"][1]-ry))
                    m["status"] = "busy"
                    robot["target"] = m
                    # plan path (list of pixel centers)
                    robot["path"] = self.path_planner.plan([rx,ry], m["pos"])
                    robot["state"] = "moving_to_machine"
            elif state == "moving_to_machine":
                if not robot["path"]:
                    robot["state"] = "waiting"
                    robot["wait_timer"] = time.time()
                else:
                    # move along path
                    wp = robot["path"][0]
                    rx, ry = robot["x"] + self.cell//2, robot["y"] + self.cell//2
                    dx, dy = wp[0] - rx, wp[1] - ry
                    dist = math.hypot(dx, dy)
                    if dist <= self.robot_speed:
                        robot["x"] = wp[0] - self.cell//2
                        robot["y"] = wp[1] - self.cell//2
                        robot["path"].pop(0)
                    else:
                        robot["x"] += (dx / dist) * self.robot_speed
                        robot["y"] += (dy / dist) * self.robot_speed
            elif state == "waiting":
                if time.time() - robot.get("wait_timer", 0) >= self.wait_time:
                    if robot.get("target"):
                        robot["target"]["status"] = "done"
                    # plan return
                    hx, hy = robot.get("home_x", robot["x"]), robot.get("home_y", robot["y"])
                    robot["path"] = self.path_planner.plan([robot["x"] + self.cell//2, robot["y"] + self.cell//2], [hx + self.cell//2, hy + self.cell//2])
                    robot["state"] = "returning_home"
            elif state == "returning_home":
                if not robot["path"]:
                    robot["state"] = "idle"
                    robot["target"] = None
                else:
                    wp = robot["path"][0]
                    rx, ry = robot["x"] + self.cell//2, robot["y"] + self.cell//2
                    dx, dy = wp[0] - rx, wp[1] - ry
                    dist = math.hypot(dx, dy)
                    if dist <= self.robot_speed:
                        robot["x"] = wp[0] - self.cell//2
                        robot["y"] = wp[1] - self.cell//2
                        robot["path"].pop(0)
                    else:
                        robot["x"] += (dx / dist) * self.robot_speed
                        robot["y"] += (dy / dist) * self.robot_speed

    def get_robot_states(self):
        # return a list of robot state dicts (positions are center coords)
        states = []
        for r in self.layout["robots"]:
            center = [r["x"] + self.cell//2, r["y"] + self.cell//2]
            states.append({
                "id": int(r["id"]),
                "pos": [float(center[0]), float(center[1])],
                "state": r.get("state", "idle"),
                "target": r.get("target")["pos"] if r.get("target") else None
            })
        return states

    def get_machines_state(self):
        # publish machines as list of {pos, status}
        return [{"pos": [float(m["pos"][0]), float(m["pos"][1])], "status": m["status"]} for m in self.layout["machines"]]

class WarehouseViewer(Node):
    """
    ROS node that runs the visualizer (Pygame) and optionally publishes states.
    """
    def __init__(self, sim: WarehouseSim):
        super().__init__("warehouse_viewer")
        pygame.init()
        self.sim = sim

        self.screen = pygame.display.set_mode((self.sim.width, self.sim.height))
        pygame.display.set_caption("Warehouse Simulation Viewer")
        self.clock = pygame.time.Clock()
        self.running = True

        # ROS publishers/subscribers
        self.state_pub = self.create_publisher(String, 'robot_states', 10)
        self.machines_pub = self.create_publisher(String, 'machines_state', 10)
        self.create_subscription(String, 'robot_cmd', self.cmd_callback, 10)

        # Timer to periodically publish states (non-blocking)
        self.create_timer(0.1, self._publish_states)

        self.get_logger().info("WarehouseViewer (ROS) initialized")

    def cmd_callback(self, msg):
        try:
            data = json.loads(msg.data)
            rid = int(data.get("robot_id"))
            vx = float(data.get("vx", 0.0))
            vy = float(data.get("vy", 0.0))
            self.sim.set_command(rid, vx, vy)
        except Exception as e:
            self.get_logger().warn(f"Malformed robot_cmd: {e}")

    def _publish_states(self):
        # publish robot_states as JSON string (list or single messages)
        states = self.sim.get_robot_states()
        for s in states:
            m = String()
            m.data = json.dumps(s)
            self.state_pub.publish(m)
        # publish machines
        mm = String()
        mm.data = json.dumps(self.sim.get_machines_state())
        self.machines_pub.publish(mm)

    # Drawing
    def draw_grid(self):
        for x in range(0, self.sim.width, self.sim.cell):
            pygame.draw.line(self.screen, (220,220,220), (x, 0), (x, self.sim.height))
        for y in range(0, self.sim.height, self.sim.cell):
            pygame.draw.line(self.screen, (220,220,220), (0, y), (self.sim.width, y))

    def draw_rects(self, elements, color):
        for e in elements:
            pygame.draw.rect(self.screen, color, pygame.Rect(e["x"], e["y"], e["w"], e["h"]))

    def draw_machines(self):
        for m in self.sim.layout["machines"]:
            col = (0,255,255) if m["status"]=="idle" else (255,255,0)
            px = int(m["pos"][0]) - self.sim.cell//2
            py = int(m["pos"][1]) - self.sim.cell//2
            pygame.draw.rect(self.screen, col, (px, py, self.sim.cell, self.sim.cell))

    def draw_robots(self):
        for r in self.sim.layout["robots"]:
            state = r.get("state", "idle")
            if state.startswith("moving"):
                color = (30,144,255)
            elif state == "idle":
                color = (34,139,34)
            else:
                color = (220,20,60)
            x, y = int(r["x"]), int(r["y"])
            pygame.draw.circle(self.screen, color, (x + self.sim.cell//2, y + self.sim.cell//2), self.sim.cell//2 - 4)
            font = pygame.font.Font(None, 20)
            text = font.render(str(r["id"]), True, COLORS["text"])
            self.screen.blit(text, (x + self.sim.cell//2 - 6, y + self.sim.cell//2 - 8))

    def run(self):
        # Main pygame loop; call sim.update each frame
        rate = 30
        while rclpy.ok() and self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False

            # advance sim
            self.sim.update(dt=1.0/rate)

            # draw
            self.screen.fill(COLORS["background"])
            self.draw_grid()
            self.draw_rects(self.sim.layout["shelves"], COLORS["shelf"])
            self.draw_rects(self.sim.layout["items"], COLORS["item"])
            self.draw_rects(self.sim.layout["delivery_zones"], COLORS["delivery"])
            self.draw_machines()
            self.draw_robots()
            pygame.display.flip()
            self.clock.tick(rate)

        pygame.quit()

# ---------------------------
# Gym Environment wrapper
# ---------------------------
class WarehouseEnv(gym.Env):
    """
    Gym wrapper around WarehouseSim for training (headless).
    Single-agent navigation: action is continuous 2D velocity [vx, vy].
    Obs: [rx, ry, gx, gy, vx, vy]
    """
    def __init__(self, num_machines=8, max_steps=500):
        super().__init__()
        # create a sim (headless, no pygame display needed)
        self.sim = WarehouseSim(num_robots=1, num_machines=num_machines)
        self.cell = self.sim.cell
        self.width = self.sim.width
        self.height = self.sim.height
        self.robot_speed_limit = 6.0
        self.max_steps = max_steps
        self.step_count = 0

        # gym spaces
        obs_high = np.array([self.width, self.height, self.width, self.height, self.robot_speed_limit, self.robot_speed_limit], dtype=np.float32)
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)
        self.action_space = spaces.Box(low=-self.robot_speed_limit, high=self.robot_speed_limit, shape=(2,), dtype=np.float32)

    def reset(self):
        # re-create sim (fresh machines & robot)
        self.sim = WarehouseSim(num_robots=1, num_machines=len(self.sim.layout["machines"]))
        self.step_count = 0
        # pick random machine as goal
        machine = random.choice(self.sim.layout["machines"])
        self.sim.layout["robots"][0]["target"] = machine
        obs = self._get_obs()
        return obs

    def step(self, action):
        # publish action as command into sim (so consistent with ROS deploy)
        vx = float(np.clip(action[0], -self.robot_speed_limit, self.robot_speed_limit))
        vy = float(np.clip(action[1], -self.robot_speed_limit, self.robot_speed_limit))
        self.sim.set_command(0, vx, vy)
        # step sim for a small number of ticks to simulate continuous effect
        for _ in range(2):
            self.sim.update(dt=1.0/30.0)
        self.step_count += 1

        # compute reward
        robot = self.sim.layout["robots"][0]
        rx, ry = robot["x"] + self.cell//2, robot["y"] + self.cell//2
        goal = robot.get("target")
        if goal:
            gx, gy = goal["pos"][0], goal["pos"][1]
        else:
            gx, gy = rx, ry
        dist = math.hypot(gx - rx, gy - ry)
        reward = -dist/100.0 - 0.01
        done = False
        info = {}
        if dist < max(8.0, self.cell * 0.25):
            reward += 10.0
            done = True
            info["success"] = True
        if self.step_count >= self.max_steps:
            done = True
        obs = self._get_obs()
        return obs, reward, done, info

    def _get_obs(self):
        r = self.sim.layout["robots"][0]
        rx, ry = r["x"] + self.cell//2, r["y"] + self.cell//2
        g = r.get("target")
        if g:
            gx, gy = g["pos"]
        else:
            gx, gy = rx, ry
        vx = 0.0
        vy = 0.0
        return np.array([rx, ry, gx, gy, vx, vy], dtype=np.float32)

    def render(self, mode='human'):
        # For quick debugging you can launch the Pygame visualizer separately.
        return None

    def close(self):
        pass

# ---------------------------
# Node entrypoint for ROS
# ---------------------------
def main(args=None):
    rclpy.init(args=args)
    sim = WarehouseSim(num_robots=1, num_machines=3)
    node = WarehouseViewer(sim)
    try:
        node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
