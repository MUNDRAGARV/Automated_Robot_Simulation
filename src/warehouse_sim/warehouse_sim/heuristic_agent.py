# heuristic_agent.py
import math
import numpy as np

class HeuristicAgent:
    """
    Greedy controller: produce velocity vector pointing to current goal, clipped to max_speed.
    """

    def __init__(self, max_speed=4.0):
        self.max_speed = max_speed

    def act(self, obs):
        # obs = [rx, ry, gx, gy, vx, vy]
        rx, ry, gx, gy = obs[0], obs[1], obs[2], obs[3]
        dx, dy = gx - rx, gy - ry
        dist = math.hypot(dx, dy)
        if dist == 0:
            return np.array([0.0, 0.0], dtype=np.float32)
        vx = (dx / dist) * min(self.max_speed, dist)
        vy = (dy / dist) * min(self.max_speed, dist)
        return np.array([vx, vy], dtype=np.float32)
