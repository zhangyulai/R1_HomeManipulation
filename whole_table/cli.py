"""Entry point for single targets or an unbroken five-item transport."""

import argparse
from contextlib import ExitStack
import re
import numpy as np
from scripts.safety import guard
from simulation.tabletop import model
from vision.yolo import Detector
from .protection import CheckedMission
from .world import NAMES


def live(task, smoke=False):
    from rendering.live import Viewer, StopPreview
    from rendering.camera import view

    class Follow(Viewer):
        def track(self):
            if self.mode != "follow":
                return
            self.base_xy += 0.13 * (self.d.qpos[:2] - self.base_xy)
            p = np.r_[self.base_xy, 0.0]
            self.cam = view(p + [-1.30, -1.24, 1.73], p + [0.10, 0, 0.75])
            self.m.vis.global_.fovy = 46.0

    with ExitStack() as stack:
        ui = Follow(stack, task.m, task.r.d, "v21", smoke)
        try:
            from time import monotonic

            ui.draw("R1 / TABLETOP")
            ui.clock = ui.last = monotonic()
            check = task.r.monitor

            def tick():
                check()
                ui.update(task.r.phase)

            task.r.monitor = tick
            r = task.run()
            if not r["success"]:
                raise SystemExit(r["reason"])
            ui.static = True
            ui.update("SUCCESS")
        except StopPreview:
            pass
        finally:
            task.vision.camera.close()
        print("Preview frames", ui.frames)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=(*NAMES, "five"), default="five")
    p.add_argument("--seed", type=int, default=92300)
    p.add_argument("--name", default="sample")
    p.add_argument("--live", action="store_true")
    p.add_argument("--smoke", action="store_true")
    opts = p.parse_args()
    if not re.fullmatch("[a-z][a-z0-9_]{0,54}", opts.name) or opts.name in {
        "evaluation",
        "challenge",
        "baseline",
        "challenge_initial",
        "verify",
        "physics",
        "survey",
        "replay",
        "five_video",
    }:
        p.error("Use a short lowercase recording label such as sample")
    if opts.name == "five" and (opts.target != "five" or opts.seed != 92300):
        p.error("five is reserved for the reference mission")
    guard()
    order = NAMES if opts.target == "five" else [opts.target]
    t = CheckedMission(
        model(), Detector(), opts.seed, order, archive=not (opts.live or opts.smoke), verbose=True
    )
    if opts.live or opts.smoke:
        return live(t, opts.smoke)
    row = t.run()
    if not row["success"] and opts.name == "five":
        t.save(row, "failed_five")
        raise SystemExit(row["reason"])
    t.save(row, opts.name)
    print(row["completed"], "items delivered in", row["duration_s"], "s")
    if not row["success"]:
        raise SystemExit(row["reason"])


if __name__ == "__main__":
    main()
