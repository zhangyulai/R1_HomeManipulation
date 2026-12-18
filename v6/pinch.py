"""500-Hz parallel gripper. Approach at lower speed near the nominal radius,
limit compressive force on both fingers and ramp the pinch after approach.
Only the catalogue radius, finger encoders enter the loop.
"""

import numpy as np
from controllers.gripper import CFG
from controllers.locomotion import blend
from simulation.tabletop import SPECS


def reference(k, label, margin=0.002):
    r = SPECS[label][0]
    knots = (
        (0, CFG["open"] * 0.5),
        (85, r + margin),
        (208, r - margin),
        (299, r - 13.5 / CFG["kp"]),
    )
    for (a, x), (b, y) in zip(knots, knots[1:]):
        if k <= b:
            return x + (y - x) * blend((k - a) / (b - a))
    return knots[-1][-1]


def pinch(g, side, label, k, margin=0.002, cap=0.15):
    target = reference(k, label, margin)
    ch = g.channels[side]
    q = g.d.qpos[g.iq[ch]]
    guarded = k > 82
    # Keep unilateral touch light. Resume the normal spring gradually.
    limit = cap + (CFG["force"] - cap) * blend((k - 209) / 80)
    g.target[ch] = np.where(guarded, np.maximum(target, q - limit / CFG["kp"]), target)
