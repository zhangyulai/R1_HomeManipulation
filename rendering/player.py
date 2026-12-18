"""MuJoCo rendering of a separate output buffer. No writes to simulation state."""

import numpy as np
import mujoco as mj
from scripts.safety import inside
from simulation.scene_builder import model
from rendering.camera import Tracking, view


class Player:
    def __init__(self, trace="demo", w=1920, h=1080, m=None):
        self.trace = trace
        with np.load(inside("outputs/traces/" + trace + ".npz"), allow_pickle=False) as f:
            self.a = dict(f)
        self.m = m if m is not None else model(True)
        self.d = mj.MjData(self.m)
        self.fps = float(self.a["fps"])
        self.cam = {k: Tracking(self.a, k) for k in ("film", "follow")}
        self.option = mj.MjvOption()
        self.option.geomgroup[:] = [1, 1, 1, 0, 1, 1]
        self.ren = mj.Renderer(self.m, h, w, max_geom=max(2600, self.m.ngeom + 200))
        self.end = (len(self.a["qpos"]) - 1) / self.fps

    def sample(self, t):
        k = np.clip(t * self.fps, 0.0, len(self.a["qpos"]) - 1)
        i = int(k)
        q0 = self.a["qpos"][i]
        q1 = self.a["qpos"][min(i + 1, len(self.a["qpos"]) - 1)]
        self.d.qpos[:] = q0 + (q1 - q0) * (k - i)
        for start in [3, 40]:
            s = slice(start, start + 4)
            if q0[s] @ q1[s] < 0:
                self.d.qpos[s] -= 2 * (k - i) * q1[s]
            mj.mju_normalize4(self.d.qpos[s])
        mj.mj_forward(self.m, self.d)
        return round(k)

    def camera(self, t, kind):
        if kind in self.cam:
            return self.cam[kind](t)
        return kind, 49.0

    def frame(self, t, kind="film"):
        self.sample(t)
        camera, fov = self.camera(t, kind)
        self.m.vis.global_.fovy = fov
        self.option.geomgroup[4:] = int(kind != "overview_camera")
        self.ren.update_scene(self.d, camera=camera, scene_option=self.option)
        return self.ren.render()

    def close(self):
        self.ren.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
