import heapq
import math

class PathPlanner:
    def __init__(self, occupancy_grid, cell_size=40):
        self.grid = occupancy_grid
        self.cell = cell_size
        self.h = len(occupancy_grid)
        self.w = len(occupancy_grid[0])

    def heuristic(self, a, b):
        return math.hypot(a[0]-b[0], a[1]-b[1])

    def plan(self, start, goal):
        """A* returning list of pixel positions."""
        sx, sy = int(start[0] // self.cell), int(start[1] // self.cell)
        gx, gy = int(goal[0] // self.cell), int(goal[1] // self.cell)
        if not (0 <= sx < self.w and 0 <= sy < self.h and 0 <= gx < self.w and 0 <= gy < self.h):
            return []

        dirs = [(1,0), (-1,0), (0,1), (0,-1)]
        open_set = [(0, (sx, sy))]
        came_from = {}
        g = {(sx, sy): 0}

        while open_set:
            _, cur = heapq.heappop(open_set)
            if cur == (gx, gy):
                break
            for dx, dy in dirs:
                nx, ny = cur[0]+dx, cur[1]+dy
                if not (0 <= nx < self.w and 0 <= ny < self.h):
                    continue
                if self.grid[ny][nx] == 1:
                    continue
                tentative = g[cur] + 1
                if tentative < g.get((nx, ny), float('inf')):
                    g[(nx, ny)] = tentative
                    f = tentative + self.heuristic((nx, ny), (gx, gy))
                    heapq.heappush(open_set, (f, (nx, ny)))
                    came_from[(nx, ny)] = cur

        # reconstruct
        path = []
        cur = (gx, gy)
        while cur in came_from:
            px = cur[0] * self.cell + self.cell // 2
            py = cur[1] * self.cell + self.cell // 2
            path.insert(0, (px, py))
            cur = came_from[cur]
        return path