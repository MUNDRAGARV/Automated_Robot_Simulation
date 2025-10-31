import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import pygame
import json

CELL_SIZE = 40
FPS = 30
ROBOT_COLOR = (0, 200, 0)
TEXT_COLOR = (255, 255, 255)
PATH = "src/warehouse_sim/config"

class ViewerNode(Node):
    def __init__(self):
        super().__init__('viewer_node')

        pygame.init()
        self.screen = pygame.display.set_mode((900, 600))
        pygame.display.set_caption("Warehouse RL Simulation Viewer")
        self.clock = pygame.time.Clock()

        self.robots = {}   # {robot_id: {"pos": (x,y)}}
        self.machines = {} # {machine_id: {"pos": (x,y), "status": str}}

        self.create_subscription(String, 'robot_states', self.robot_callback, 10)
        self.create_subscription(String, 'machines_state', self.machine_callback, 10)

        self.get_logger().info("Viewer initialized. Waiting for updates...")

    def robot_callback(self, msg):
        try:
            data = json.loads(msg.data)
            rid = data["id"]
            self.robots[rid] = {"pos": tuple(data["pos"])}
        except Exception as e:
            self.get_logger().error(f"Robot callback error: {e}")

    def machine_callback(self, msg):
        try:
            data = json.loads(msg.data)
            for m in data.get("machines", []):
                self.machines[m["id"]] = {"pos": (m["x"], m["y"]), "status": "idle"}
        except Exception as e:
            self.get_logger().error(f"Machine callback error: {e}")

    def draw_grid(self):
        for x in range(0, 900, CELL_SIZE):
            pygame.draw.line(self.screen, (50, 50, 50), (x, 0), (x, 600))
        for y in range(0, 600, CELL_SIZE):
            pygame.draw.line(self.screen, (50, 50, 50), (0, y), (900, y))

    def draw_robots(self):
        for rid, info in self.robots.items():
            x, y = info["pos"]
            pygame.draw.circle(self.screen, ROBOT_COLOR, (int(x), int(y)), 12)
            font = pygame.font.SysFont("Arial", 14)
            label = font.render(str(rid), True, TEXT_COLOR)
            self.screen.blit(label, (x - 5, y - 25))

    def draw_machines(self):
        for mid, info in self.machines.items():
            x, y = info["pos"]
            rect = pygame.Rect(x - 15, y - 15, 30, 30)
            pygame.draw.rect(self.screen, (100, 150, 255), rect)
            pygame.draw.rect(self.screen, (255, 255, 255), rect, 1)
            font = pygame.font.SysFont("Arial", 12)
            label = font.render(str(mid), True, TEXT_COLOR)
            self.screen.blit(label, (x - 5, y + 20))

    def run(self):
        while rclpy.ok():
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return
            self.screen.fill((30, 30, 30))
            self.draw_grid()
            self.draw_machines()
            self.draw_robots()
            pygame.display.flip()
            self.clock.tick(FPS)


def main(args=None):
    rclpy.init(args=args)
    node = ViewerNode()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()
        pygame.quit()


if __name__ == '__main__':
    main()
