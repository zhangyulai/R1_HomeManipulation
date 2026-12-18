"""Synchronous RGB-D exposures on a separate EGL thread, including in the live viewer."""

from concurrent.futures import ThreadPoolExecutor
import mujoco as mj
import numpy as np
from vision.detector import Frame

CAMERAS = ("head_camera", "left_wrist_camera", "right_wrist_camera")


class Cameras:
    def __init__(self, m, width=960, height=540):
        self.m = m
        self.width = width
        self.height = height
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="onboard_rgbd")
        self.renderer = None
        self.opt = mj.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 1, 1]

    def _capture(self, data, name):
        if name not in CAMERAS:
            raise ValueError(name)
        c = self.m.camera(name).id
        if self.renderer is None:
            self.renderer = mj.Renderer(self.m, height=self.height, width=self.width, max_geom=2600)
        r = self.renderer
        r.update_scene(data, camera=name, scene_option=self.opt)
        rgb = r.render()
        r.enable_depth_rendering()
        try:
            depth = r.render()
        finally:
            r.disable_depth_rendering()
        f = 0.5 * self.height / np.tan(np.deg2rad(self.m.cam_fovy[c] / 2))
        k = np.array([[f, 0.0, self.width / 2], [0.0, f, self.height / 2], [0.0, 0.0, 1.0]])
        rot = data.cam_xmat[c].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        return Frame(rgb, depth, k, data.cam_xpos[c].copy(), rot)

    def capture(self, data, name):
        # Simulation is paused for both passes. No extrapolation or subsequent physical step.
        return self.executor.submit(self._capture, data, name).result()

    def close(self):
        if self.renderer is not None:
            self.executor.submit(self.renderer.close).result()
            self.renderer = None
        self.executor.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
