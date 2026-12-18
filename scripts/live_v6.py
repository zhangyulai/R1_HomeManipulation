"""Interactive V6 viewer with optional faster pacing. No saved trajectory is used.

bash scripts/run_v6_live.sh --refined --speed 4
Use + / - to change speed, R for real time, M for uncapped, Space to pause.
"""

import argparse
from contextlib import ExitStack, nullcontext
from time import monotonic

import cv2
import numpy as np

from v6 import cli
from v6.retest import controller
from rendering.camera import view
from rendering.live import Viewer, StopPreview, glfw
from scripts.safety import guard
from scripts.live_rgbd import WindowCameras


class LiveViewer(Viewer):
    """Pace wall time independently of physics and camera sampling."""

    def __init__(self, stack, task, speed, fps):
        super().__init__(stack, task.m, task.r.d, "V6", False)
        self.speed = speed
        self.frame_period = 1.0 / fps
        self.rate = 0.0
        glfw.swap_interval(0)
        self.reset_clock()
        self.last_draw = -float("inf")

    def reset_clock(self):
        self.wall_start = self.rate_start = monotonic()
        self.sim_start = self.rate_sim = self.d.time
        self.rate = 0.0

    def track(self):
        # Same follow camera as the standard live viewer.
        if self.mode == "follow":
            self.base_xy += 0.13 * (self.d.qpos[:2] - self.base_xy)
            p = np.r_[self.base_xy, 0.0]
            self.cam = view(p + [-1.30, -1.24, 1.73], p + [0.10, 0, 0.75])
            self.m.vis.global_.fovy = 46.0

    def key(self, w, k, scan, action, mods):
        if action != glfw.PRESS:
            return
        if k in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            self.speed = self.speed * 2 if self.speed < 8 else float("inf")
        elif k in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            self.speed = min(8, max(0.5, self.speed / 2))
        elif k == glfw.KEY_R:
            self.speed = 1
        elif k == glfw.KEY_M:
            self.speed = float("inf")
        else:
            super().key(w, k, scan, action, mods)
            if k != glfw.KEY_SPACE:
                return
        self.reset_clock()

    def display(self, phase, now):
        if now - self.rate_start >= 1 and not (self.paused or self.static):
            self.rate = (self.d.time - self.rate_sim) / (now - self.rate_start)
            self.rate_start, self.rate_sim = now, self.d.time
        target = "MAX" if self.speed == float("inf") else f"{self.speed:g}x"
        rate = f"{self.rate:.2f}x" if self.rate and not self.paused else "--"
        self.draw(f"{phase}    target {target}    actual {rate}    +/-  R  M")
        self.last_draw = now

    def update(self, phase):
        self.track()
        glfw.poll_events()
        while True:
            if glfw.window_should_close(self.win):
                raise StopPreview
            now = monotonic()
            if self.paused or self.static:
                self.display(phase, now)
                glfw.wait_events_timeout(self.frame_period)
                continue
            # Wait only when ahead. Do not rush through a long perception stall.
            target = self.wall_start + (self.d.time - self.sim_start) / self.speed
            if target > now:
                glfw.wait_events_timeout(target - now)
                continue
            if now - target > 0.12:
                self.wall_start += now - target
            if now - self.last_draw >= self.frame_period:
                self.display(phase, now)
            return


def preview(task, args):
    with ExitStack() as stack:
        ui = LiveViewer(stack, task, args.speed, args.fps)
        previous = task.vision.camera
        task.vision.camera = WindowCameras(previous, ui.gl)
        previous.close()
        stack.callback(task.vision.camera.close)
        monitor = task.r.monitor

        def tick():
            monitor()
            ui.update(task.r.phase)

        task.r.monitor = tick
        try:
            ui.display("START", monotonic())
            ui.reset_clock()
            start = monotonic()
            row = task.run()
            elapsed = monotonic() - start
            row.update(physical_success=row["success"], physical_reason=row["reason"])
            reason = cli.cold.assess(row)
            print(f"V6: {row['duration_s']:.2f}s simulated in {elapsed:.2f}s "
                  f"({row['duration_s']/elapsed:.2f}x), {row['steps']} physics steps, "
                  f"{row['views']} views, {row['servo']['updates']} wrist updates, "
                  f"{ui.frames} frames, collisions={row['collision'][:1]}")
            if reason or not row["success"]:
                raise SystemExit(reason or row["reason"] or "Incomplete task")
            ui.static = True
            ui.display("SUCCESS", monotonic())
            if not args.exit_on_success:
                ui.update("SUCCESS")
        except StopPreview:
            print("Preview closed")
        finally:
            task.r.monitor = monitor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=int, default=610007)
    p.add_argument("--refined", action="store_true")
    p.add_argument("--request")
    p.add_argument("--arm", choices=("left", "right", "auto"), default="auto")
    p.add_argument("--speed", choices=("0.5", "1", "2", "4", "8", "max"), default="4")
    p.add_argument("--fps", type=int, default=30, help="Viewer frame rate limit (10–60)")
    p.add_argument("--exit-on-success", action="store_true")
    args = p.parse_args()
    if not 10 <= args.fps <= 60:
        p.error("--fps must be between 10 and 60")
    args.speed = float("inf") if args.speed == "max" else float(args.speed)
    guard()
    cv2.setNumThreads(1)
    case = cli.choose(args.case)
    if args.request:
        case = dict(case, order=cli.parse(args.request))
    print("V6 live   +/- speed   R real time   M maximum   Space pause   Esc exit")
    with controller() if args.refined else nullcontext():
        task = cli.build(case, cli.Detector(), False, True)
        cli.select(task, args.arm)
        preview(task, args)


if __name__ == "__main__":
    main()
