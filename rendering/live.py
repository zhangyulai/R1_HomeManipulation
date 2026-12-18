"""Interactive, motor-driven R1 preview. The viewer never loads or saves a trace."""

import argparse
from contextlib import ExitStack
import os
import sys
import time

if __name__ == "__main__" and "--smoke" in sys.argv:
    os.environ["MUJOCO_GL"] = "egl"

import glfw
import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator

from controllers.gripper import Grippers
from controllers.locomotion import Walk
from controllers.whole_body import WholeBody
from rendering.camera import FOLLOW, view
from scripts import show_grippers
from scripts.safety import inside
from simulation.scene_builder import model
from tasks.can_transport import Transport

STAGES = ("scene", "robot", "gripper", "grasp", "walk", "navigate", "carry", "place", "demo")
CAMERAS = ("overview", "third_person", "front", "grasp", "place", "head", "left_wrist", "right_wrist")


class StopPreview(Exception):
    """User exit or successful end of the short offscreen check."""


def studio():
    """Initial double-support pose from the bilateral gripper experiment."""
    m = show_grippers.studio()
    d = mj.MjData(m)
    upper = np.array(
        [0.0, 0.0, -0.55, 0.42, -0.15, 0.43, -0.46, -0.55, -0.42, 0.15, 0.43, 0.46, 0.19, 0.0]
    )
    q = Walk(m, [0.0, 0.0, 0.0], [0.25, 0.0, 0.0], upper=upper).q[0].copy()
    q[m.jnt_qposadr[m.actuator_trnid[26:, 0]]] = 0.0425
    d.qpos[:] = q
    mj.mj_forward(m, d)
    return m, d


def exercise(m, d, display):
    """Apply the same 500 Hz forces and targets used by scripts.show_grippers."""
    q = d.qpos.copy()
    v = np.zeros(m.nv)
    body = WholeBody(m)
    body.freq[:18] = 33.0
    hands = Grippers(m, d)
    for i in range(round(show_grippers.SECONDS / m.opt.timestep)):
        widths = show_grippers.target(i * m.opt.timestep)
        mj.mj_step1(m, d)
        body.torque(d, q, v, v, 0.5)
        for side, width in zip(show_grippers.SIDES, widths):
            hands.set_gripper_width(side, width)
        hands.drive()
        mj.mj_step2(m, d)
        if i % 10 == 9:
            if d.qpos[2] < 0.5 or np.any(d.warning.number):
                raise FloatingPointError("Gripper experiment lost balance")
            display(
                "GRIPPER   L %.1f mm   R %.1f mm"
                % tuple(1000 * hands.get_gripper_width(s) for s in show_grippers.SIDES)
            )


class Viewer:
    def __init__(self, stack, m, d, stage, smoke):
        self.m, self.d, self.stage, self.smoke = m, d, stage, smoke
        self.paused = False
        self.hud = True
        self.frames = 0
        self.static = stage in ("scene", "robot")
        self.cameras = {
            i: name + "_camera"
            for i, name in enumerate(CAMERAS, 1)
            if mj.mj_name2id(m, mj.mjtObj.mjOBJ_CAMERA, name + "_camera") >= 0
        }
        self.base_xy = d.qpos[:2].copy()
        keys = np.asarray(FOLLOW)
        self.spline = PchipInterpolator(keys[:, 0], keys[:, 1:])
        self.cam = mj.MjvCamera()
        self.opt = mj.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 1, 1]
        self.scene = mj.MjvScene(m, maxgeom=max(2600, m.ngeom + 200))
        if smoke:
            if "egl" not in mj.GLContext.__module__:
                raise SystemExit("Use MUJOCO_GL=egl for a windowless smoke test")
            ctx = mj.GLContext(640, 360)
            stack.callback(ctx.free)
            ctx.make_current()
        else:
            if not glfw.init():
                raise SystemExit("GLFW needs a graphical session. Use --smoke for headless testing.")
            stack.callback(glfw.terminate)
            # The onboard RGB-D thread uses MuJoCo's EGL renderer. On NVIDIA,
            # a native GLX window can prevent its first eglMakeCurrent call.
            if mj.GLContext.__module__.startswith("mujoco.egl"):
                glfw.window_hint(glfw.CONTEXT_CREATION_API, glfw.EGL_CONTEXT_API)
            self.win = glfw.create_window(1280, 720, "Unitree R1   |   " + stage, None, None)
            if not self.win:
                raise SystemExit("GLFW could not create a window")
            stack.callback(glfw.destroy_window, self.win)
            glfw.make_context_current(self.win)
            glfw.swap_interval(1)
            glfw.set_key_callback(self.win, self.key)
            self.cursor = glfw.get_cursor_pos(self.win)
            glfw.set_cursor_pos_callback(self.win, self.drag)
            glfw.set_scroll_callback(
                self.win, lambda w, x, y: self.move(mj.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.048 * y)
            )
        self.gl = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100)
        stack.callback(self.gl.free)
        mj.mjr_setBuffer(
            mj.mjtFramebuffer.mjFB_OFFSCREEN if smoke else mj.mjtFramebuffer.mjFB_WINDOW, self.gl
        )
        self.reset_view()

    def reset_view(self):
        self.mode = "follow"
        self.base_xy[:] = self.d.qpos[:2]
        if self.stage == "scene":
            self.cam = view([0.1, 1.58, 11.0], [0.1, 1.60, 0.0])
            self.m.vis.global_.fovy = 56.0
            self.mode = "free"
        elif self.stage in ("robot", "gripper"):
            self.cam = view([2.15, -1.10, 1.1], [0.02, 0, 0.68])
            self.m.vis.global_.fovy = 40.0
        else:
            self.track()

    def track(self):
        if self.stage in ("scene", "robot", "gripper") or self.mode != "follow":
            return
        # The navigation-only run omits the pick and lift section of FOLLOW.
        t = self.d.time
        if self.stage == "navigate" and t >= 7.72:
            t += 12.46
        elif self.stage == "grasp":
            t += 6.08
        self.base_xy += 0.17 * (self.d.qpos[:2] - self.base_xy)
        p = np.r_[self.base_xy, 0.0]
        state = self.spline(np.clip(t, 0.0, 55.72))
        self.cam = view(p + state[:3], p + state[3:6])
        self.m.vis.global_.fovy = state[6]

    def fixed(self, key):
        if key in self.cameras:
            self.mode = self.cameras[key]
            self.cam.type = mj.mjtCamera.mjCAMERA_FIXED
            self.cam.fixedcamid = self.m.camera(self.mode).id

    def key(self, w, k, scan, action, mods):
        if action != glfw.PRESS:
            return
        if k == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(w, True)
        elif k == glfw.KEY_SPACE and not self.static:
            self.paused = not self.paused
        elif k == glfw.KEY_H:
            self.hud = not self.hud
        elif k in (glfw.KEY_F, glfw.KEY_0):
            self.reset_view()
        elif glfw.KEY_1 <= k <= glfw.KEY_8:
            self.fixed(k - glfw.KEY_0)

    def move(self, action, dx, dy):
        if self.cam.type == mj.mjtCamera.mjCAMERA_FIXED:
            i = self.cam.fixedcamid
            eye = self.d.cam_xpos[i]
            axis = self.d.cam_xmat[i].reshape(3, 3)[:, 2]
            depth = np.clip(np.linalg.norm(eye - self.d.xpos[1]), 0.25, 11.0)
            self.cam = view(eye, eye - depth * axis)
            self.m.vis.global_.fovy = self.m.cam_fovy[i]
        self.mode = "free"
        mj.mjv_moveCamera(self.m, action, dx, dy, self.cam)

    def drag(self, w, x, y):
        dx, dy = x - self.cursor[0], y - self.cursor[1]
        self.cursor = x, y
        height = max(1, glfw.get_window_size(w)[1])
        if glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_LEFT):
            self.move(mj.mjtMouse.mjMOUSE_ROTATE_V, dx / height, dy / height)
        elif glfw.get_mouse_button(w, glfw.MOUSE_BUTTON_RIGHT):
            self.move(mj.mjtMouse.mjMOUSE_MOVE_V, dx / height, dy / height)

    def draw(self, phase):
        w, h = (640, 360) if self.smoke else glfw.get_framebuffer_size(self.win)
        if not w or not h:
            return
        viewport = mj.MjrRect(0, 0, w, h)
        high = self.cam.lookat[2] - self.cam.distance * np.sin(np.radians(self.cam.elevation)) > 3.15
        top = self.mode == "overview_camera" or (self.mode == "free" and high)
        self.opt.geomgroup[4:] = int(not top)
        mj.mjv_updateScene(
            self.m, self.d, self.opt, None, self.cam, mj.mjtCatBit.mjCAT_ALL, self.scene
        )
        mj.mjr_render(viewport, self.scene, self.gl)
        if self.hud:
            label = "PAUSED" if self.paused else ("STATIC" if self.static else "LIVE")
            title = f"{label}   {self.d.time:05.2f} s    {phase}    {self.mode}"
            helptext = (
                "F  reset     Drag  orbit     Right drag  pan     Wheel  zoom     H  HUD     Esc  exit"
            )
            if not self.static:
                helptext += "     Space  pause"
            cameras = "    ".join(f"{n}  {k[:-7].replace('_', ' ')}" for n, k in self.cameras.items())
            if w < 800:
                helptext = "F  reset   Drag  orbit   RMB  pan   Wheel  zoom   H  HUD   Esc  exit"
                if not self.static:
                    helptext += "   Space  pause"
                cameras = "    ".join(
                    f"{n} {k[:-7].replace('_', ' ')}" for n, k in self.cameras.items()
                )
            for anchor, text in [
                (mj.mjtGridPos.mjGRID_TOPLEFT, title),
                (mj.mjtGridPos.mjGRID_BOTTOMLEFT, helptext + "\n" + cameras),
            ]:
                mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, anchor, viewport, text, "", self.gl)
        if self.smoke:
            pixels = np.empty((h, w, 3), np.uint8)
            mj.mjr_readPixels(pixels, None, viewport, self.gl)
            if self.scene.ngeom < 5 or pixels[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4].std() < 1:
                raise FloatingPointError("No usable offscreen image")
        else:
            glfw.swap_buffers(self.win)
        self.frames += 1

    def update(self, phase):
        self.track()
        if self.smoke:
            end = 0.80 if self.stage == "gripper" else 0.20
            if self.d.time + 1e-8 >= end:
                self.draw(phase)
                raise StopPreview
            return
        while True:
            glfw.poll_events()
            if glfw.window_should_close(self.win):
                raise StopPreview
            now = time.monotonic()
            if self.paused or self.static:
                self.draw(phase)
                glfw.wait_events_timeout(0.025)
                self.clock = time.monotonic() - self.d.time
                continue
            due = self.clock + self.d.time
            if due > now:
                glfw.wait_events_timeout(due - now)
                continue
            # When rendering lags, drop display frames only. Never skip a physics step.
            if now - due > 0.12:
                self.clock = now - self.d.time
            if now - self.last >= 0.018:
                self.draw(phase)
                self.last = now
            return

    def run(self, task):
        self.draw(self.stage.upper())
        self.clock = self.last = time.monotonic()
        if self.static and self.smoke:
            self.move(mj.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.03)
            self.draw("ZOOM")
            self.fixed(6)
            self.draw("HEAD")
            return
        if self.static:
            self.update(self.stage.upper())
        if task is None:
            exercise(self.m, self.d, self.update)
            status = "FINISHED"
        else:
            guard = task.r.monitor

            def monitored_tick():
                guard()
                self.update(task.r.phase)

            task.r.monitor = monitored_tick
            score = task.run()
            if not score["finished"]:
                raise SystemExit(score["reason"])
            status = task.r.phase
        self.static = True
        self.update(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="demo")
    parser.add_argument(
        "--smoke", action="store_true", help="Run a short EGL check without a desktop window"
    )
    args = parser.parse_args()
    task = None
    if args.stage in ("robot", "gripper"):
        m, d = studio()
    else:
        for filename in ("cola.png", "body.obj", "lip.obj", "heel.obj", "tab.obj"):
            if not inside("assets/objects/cola_can/" + filename).is_file():
                raise FileNotFoundError(filename)
        m = model(full=True)
        task = Transport(
            m, "demo" if args.stage == "scene" else args.stage, None, args.stage != "scene"
        )
        d = task.r.d
    with ExitStack() as stack:
        ui = Viewer(stack, m, d, args.stage, args.smoke)
        try:
            ui.run(task)
        except StopPreview:
            pass
        if args.smoke:
            print(
                f"EGL OK   {args.stage}   {d.time:.3f} s   {ui.frames} frames   {ui.scene.ngeom} geoms"
            )


if __name__ == "__main__":
    main()
