"""Use the ordinary unloaded approach when there is ample turning room.

The safety extension for narrow endpoint approaches is kept unchanged in
recenter_safe. Choose the route on the current measured occupancy, independent
of scenario, apartment, reset or any ground truth.
"""
from unittest.mock import patch
import numpy as np

from . import recenter, recenter_safe


def select(task):
    direct = task.transfer
    recenter_safe.around(task)
    rounded = task.transfer

    def approach(goal, side, line):
        at = task.walker.at[:2]
        depth = float(at @ side - line)
        if depth < 0.48 and not task.r.carrying:
            nominal = at + (0.74 - depth) * side
            path = np.linspace(at, nominal, 72)
            gap = float(np.min(task.nav.grid.clearance(path)))
            # At >=0.50 m the original endpoint search selects the straight
            # option: clearance scores saturate there and offsets incur cost.
            task.nav.recovery.append(
                dict(
                    action="check_turning_room",
                    t=float(task.r.d.time),
                    gap_m=gap,
                    direct=gap >= 0.50,
                )
            )
            if gap >= 0.50:
                return direct(goal, side, line)
        return rounded(goal, side, line)

    task.transfer = approach


def build(h, c, net, archive=False, verbose=False, update=None):
    with patch.object(recenter_safe, "install", install):
        return recenter.build(h, c, net, archive, verbose, update)


def install(task):
    recenter_safe.coplanar_echo(task)
    select(task)
