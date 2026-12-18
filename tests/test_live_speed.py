"""V6 preview clock tests and an optional desktop RGB-D regression."""

from contextlib import ExitStack
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np

from scripts import live_v6 as live
from vision.camera import CAMERAS


class PacingTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.ui = ui = live.LiveViewer.__new__(live.LiveViewer)
        ui.speed = 4
        ui.win = object()
        ui.paused = ui.static = False
        ui.d = SimpleNamespace(time=0.0)
        ui.frame_period = 1 / 30
        ui.last_draw = self.now
        ui.track = Mock()
        ui.draw = Mock()
        for owner, attr, func in (
            (live, "monotonic", lambda: self.now),
            (live.glfw, "poll_events", lambda: None),
            (live.glfw, "window_should_close", lambda win: False),
            (live.glfw, "wait_events_timeout", self.wait),
        ):
            p = patch.object(owner, attr, func)
            p.start()
            self.addCleanup(p.stop)
        ui.reset_clock()

    def wait(self, dt):
        self.assertGreater(dt, 0)
        self.now += dt

    def press(self, key):
        self.ui.key(self.ui.win, key, 0, live.glfw.PRESS, 0)

    def test_speed_and_display_budget(self):
        for tick in range(1, 51):
            self.ui.d.time = tick / 50
            self.ui.update("STAND")
        self.assertAlmostEqual(self.now, 10.25)
        self.assertEqual(self.ui.d.time, 1)
        self.assertEqual(self.ui.track.call_count, 50)
        self.assertTrue(5 <= self.ui.draw.call_count <= 8)

    def test_max_and_live_speed_changes(self):
        self.press(live.glfw.KEY_M)
        self.ui.d.time = 1
        self.ui.update("WALK")
        self.assertEqual(self.now, 10)
        self.press(live.glfw.KEY_MINUS)
        self.assertEqual(self.ui.speed, 8)
        self.press(live.glfw.KEY_R)
        self.ui.d.time = 1.02
        self.ui.update("WALK")
        self.assertAlmostEqual(self.now, 10.02)
        self.press(live.glfw.KEY_EQUAL)
        self.assertEqual(self.ui.speed, 2)

    def test_pause_and_resume(self):
        def resume(dt):
            self.now += 3.0
            self.press(live.glfw.KEY_SPACE)
        self.press(live.glfw.KEY_SPACE)
        with patch.object(live.glfw, "wait_events_timeout", resume):
            self.ui.update("WALK")
        self.assertFalse(self.ui.paused)
        self.ui.d.time = 0.02
        self.ui.update("WALK")
        self.assertAlmostEqual(self.now, 13.005)

    def test_sensor_delay_resets_deadline(self):
        self.now += 0.8
        self.ui.d.time = 0.02
        self.ui.update("SEARCH")
        self.ui.d.time = 0.04
        self.ui.update("SEARCH")
        self.assertAlmostEqual(self.now, 10.805)


@unittest.skipUnless(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"), "needs a desktop")
class SensorTest(unittest.TestCase):
    def test_shared_buffer_can_return_to_window(self):
        task = live.cli.build(live.cli.choose(610007), live.cli.Detector(), False, False)
        create = live.glfw.create_window

        def hidden(*args):
            live.glfw.window_hint(live.glfw.VISIBLE, live.glfw.FALSE)
            return create(*args)

        with ExitStack() as stack, patch.object(live.glfw, "create_window", hidden):
            ui = live.LiveViewer(stack, task, 4, 30)
            old = task.vision.camera
            old.close()
            camera = stack.enter_context(live.WindowCameras(old, ui.gl))
            mj.mj_forward(task.m, task.r.d)
            original = ui.gl.readDepthMap
            for key, name in enumerate(CAMERAS, 6):
                ui.fixed(key)
                ui.display("TEST", live.monotonic())
                frame = camera.capture(task.r.d, name)
                self.assertGreater(frame.rgb.std(), 1)
                self.assertTrue(np.all(np.isfinite(frame.depth) & (frame.depth > 0)))
                self.assertEqual(ui.gl.currentBuffer, mj.mjtFramebuffer.mjFB_WINDOW)
                self.assertEqual(ui.gl.readDepthMap, original)
            camera.close()
            ui.display("SUCCESS", live.monotonic())
            self.assertEqual(ui.frames, 4)


if __name__ == "__main__":
    unittest.main()
