"""Read the static home layout from MuJoCo and validate the reduced-speed docking route."""

import heapq
import numpy as np
from PIL import Image, ImageDraw
from scripts.safety import inside
from simulation.scene_builder import TASK


class Grid:
    def __init__(self, m, res=0.04):
        self.res = res
        self.origin = np.array([-4.8, -3.5])
        self.size = (246, 256)
        x, y = np.indices(self.size) * res + self.origin[:, None, None]
        self.free = np.ones(self.size, bool)
        self.blocked = np.zeros(self.size, bool)
        self.clearance = np.full(self.size, np.inf)
        for g in range(m.ngeom):
            if m.geom_bodyid[g] or not m.geom_contype[g] or m.geom(g).name == "floor":
                continue
            n = m.geom(g).name
            xy = m.geom_pos[g, :2]
            d = np.hypot(
                np.maximum(0, abs(x - xy[0]) - m.geom_size[g, 0]),
                np.maximum(0, abs(y - xy[1]) - m.geom_size[g, 1]),
            )
            self.clearance = np.minimum(self.clearance, d)
            self.blocked |= d < 0.01
            # Only the two known worktops have a narrower precision approach zone.
            self.free &= d >= (0.265 if n.startswith("table_") else 0.51)

    def cell(self, xy):
        return tuple(np.rint((np.asarray(xy)[:2] - self.origin) / self.res).astype(int))

    def astar(self, start, target):
        a = self.cell(start)
        b = self.cell(target)
        queue = [(0.0, a)]
        cost = {a: 0.0}
        prev = {a: None}
        while queue:
            _, p = heapq.heappop(queue)
            if p == b:
                path = []
                while p is not None:
                    path.append(p)
                    p = prev[p]
                return np.array(path[::-1]) * self.res + self.origin
            for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                x, y = p[0] + i, p[1] + j
                if not (0 <= x < self.size[0] and 0 <= y < self.size[1] and self.free[x, y]):
                    continue
                if not self.free[x, p[1]] or not self.free[p[0], y]:
                    continue
                c = cost[p] + np.hypot(i, j)
                if c < cost.get((x, y), np.inf):
                    prev[x, y] = p
                    cost[x, y] = c
                    heapq.heappush(queue, (c + np.hypot(b[0] - x, b[1] - y), (x, y)))
        raise ValueError("A* cannot reach workstation")

    def segment(self, start, end):
        path = self.astar(start, end)
        for p in np.linspace(start, end, 200):
            if not self.free[self.cell(p)]:
                raise ValueError("The direct corridor is obstructed. Stop before stepping.")
        return path

    def draw(self):
        points = [TASK[k] for k in ["start", "pick", "turn", "place"]]
        a = np.full((*self.size, 3), [241, 235, 222], np.uint8)
        a[~self.free] = [193, 178, 160]
        a[self.blocked] = [72, 68, 60]
        im = Image.fromarray(a[:, ::-1].transpose(1, 0, 2)).resize(
            (984, 1024), Image.Resampling.NEAREST
        )
        draw = ImageDraw.Draw(im)

        def loc(pt):
            x, y = self.cell(pt)
            return (int(x) * 4 + 2, (self.size[1] - 1 - int(y)) * 4 + 2)

        for i in range(3):
            route = self.segment(points[i], points[i + 1])
            draw.line([loc(p) for p in route], fill=("#29787d" if not i else "#bf4220"), width=6)
        for p in points:
            x, y = loc(p)
            draw.ellipse([x - 7, y - 7, x + 7, y + 7], fill="#f7a430", outline="#71320b", width=2)
        im.save(inside("outputs/images/11_navigation.png"))
