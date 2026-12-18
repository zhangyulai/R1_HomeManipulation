"""Desktop regression for the live window sharing a process with the RGB-D worker.

Run from the project root after sourcing runtime.env:
python -m unittest discover -s tests -p test_live_rgbd.py -v
"""

from contextlib import ExitStack
import os
import unittest
from unittest.mock import patch

import glfw
import mujoco as mj
import numpy as np

from rendering.live import Viewer
from vision.camera import CAMERAS


@unittest.skipUnless(
    (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
    and os.getenv("MUJOCO_GL", "").lower() == "egl",
    "needs a desktop with the project's EGL backend",
)
class LiveRgbdTest(unittest.TestCase):
    def test_window_and_cameras_alternate(self):
        from v6.cli import choose
        from v6.trial import build
        from vision.yolo import Detector

        create = glfw.create_window

        def hidden_window(*args):
            glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
            return create(*args)

        with ExitStack() as stack:
            task = build(choose(610007), Detector(), False, False)
            with patch.object(glfw, "create_window", hidden_window):
                viewer = Viewer(stack, task.m, task.r.d, "v21", smoke=False)
            # Close the worker renderer before GLFW tears down the desktop.
            camera = stack.enter_context(task.vision.camera)
            mj.mj_forward(task.m, task.r.d)
            viewer.draw("EXPLORE")
            for key, name in enumerate(CAMERAS, start=6):
                with self.subTest(camera=name):
                    frame = camera.capture(task.r.d, name)
                    self.assertGreater(frame.rgb.std(), 1.0)
                    self.assertTrue(np.isfinite(frame.depth).all())
                    self.assertTrue((frame.depth > 0).all())
                    viewer.fixed(key)
                    self.assertEqual(viewer.mode, name)
                    viewer.draw("EXPLORE")
            self.assertEqual(viewer.frames, 4)


if __name__ == "__main__":
    unittest.main()
