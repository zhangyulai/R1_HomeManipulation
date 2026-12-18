"""Extra perception guards for colour overlap, occlusion, and crossing reversals."""

import numpy as np
from v5.slam import _between
from tasks.state_machine import Fault


def install(task):
    nav, r, odo = task.nav, task.r, task.odom
    tracker = nav.grid.courier
    fit = nav.fit
    recover = task.recover
    view = task.vision.observe
    log = dict(rejected_windows=[], promoted=[], masked=0)
    latest = []

    def capture(d, cam, stage):
        f = view(d, cam, stage)
        if cam == "head" and stage != "check_tracking" and not odo.map.lost:
            latest[:] = [f]
        return f

    def backup():
        # A frame can be useful for recovery despite inadequate parallax for a
        # regular SLAM keyframe. Preserve the most recent observed view at rest.
        g = odo.map
        if latest and g.nodes and round(odo.time, 3) not in g.anchor:
            f = odo._depth_sample(latest[0])
            i = len(g.nodes)
            g.nodes.append(odo.pose.copy())
            g.edges.append((i - 1, i, _between(g.nodes[-2], g.nodes[-1]), "motion"))
            g.insert(odo, f)
            log["promoted"].append(float(odo.time))
        return recover()

    def screen(f, points, v, u, t):
        if r.carrying:
            # Reject surfaces in the carrying envelope before fitting a moving
            # torso or seat. Do not modify pixels, obstacle votes or stored frames.
            close = np.linalg.norm(points[:, :2] - odo.stance[:2], axis=1) < 0.56
            if close.any():
                points = points.copy()
                points[close, 2] = -1
                log["masked"] += 1
        return tracker(f, points, v, u, t)

    def measured(now, forward):
        candidate = fit(now, forward)
        if candidate is not None and nav.traffic.last["hypotheses"] > 16:
            log["rejected_windows"].append(
                dict(t=float(now), hypotheses=nav.traffic.last["hypotheses"])
            )
            return None
        return candidate

    nav.fit = measured
    nav.grid.courier = screen
    task.recover = backup
    task.vision.observe = capture
    run = task.run

    def finish():
        row = run()
        row["feedback"] = log
        return row

    task.run = finish
    return task
