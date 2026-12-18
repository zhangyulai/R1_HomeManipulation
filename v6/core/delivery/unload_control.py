"""Smooth the same actuator references at each 2 ms motor step for fruit only."""

from dataclasses import dataclass

from controllers.gripper import CFG, Grippers
from controllers.locomotion import blend
from simulation.tabletop import SPECS

DT = 0.002
STEPS = 300


@dataclass(frozen=True)
class Profile:
    unload_s: float
    open_at_s: float
    fully_open_s: float = 0.52
    power: float = 3.0

    def values(self, step):
        # Feasible per-finger force limit and total aperture in SI units.
        t = step * DT
        limit = CFG["force"] * (1 - blend(t / self.unload_s)) ** self.power
        spread = blend((t - self.open_at_s) / (self.fully_open_s - self.open_at_s))
        closed = 2 * SPECS["apple"][0] - 2 * 13.5 / CFG["kp"]
        return limit, closed + (CFG["open"] - closed) * spread

    def apply(self, g, side, step):
        limit, width = self.values(step)
        # Avoid applying the legacy cubic force map twice. Both commands
        # still pass through the native gripper clips, PD and effort limits.
        Grippers.set_gripper_force(g, side, limit)
        Grippers.set_gripper_width(g, side, width)
