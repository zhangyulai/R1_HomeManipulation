"""Optional post-evaluation recovery. The original V5 policy stays unchanged.

The loaded crossing ends at the *start* of the next sidestep. Protect that
stance against swing into a side wall when shifting weight for table docking.
Only the current RGB-D grid and the visually measured receiver are consulted.
"""

from unittest.mock import patch

import numpy as np

from .mission import Mission
from .navigation import across, norm, unit


def landing_risk(point, clearance, desk, lateral):
    """Check a single crossing endpoint in the observed corridor frame."""
    side_distance = abs(float((point - desk[:2]) @ lateral))
    overhang = side_distance - 0.5 * desk[3]
    # Remain within roughly one shoulder radius beyond a table end. Outside
    # the table span reserve room for an extra weight shift (one map cell)
    # before turning or beginning the first lateral docking step.
    if overhang > 0.32:
        return "beyond receiver approach"
    if overhang > 0.0 and clearance < 0.41:
        return "insufficient shoulder clearance"
    return None


class RecoveryMission(Mission):
    """Use exactly the V5 constructor, controller and reporting interfaces."""

    def forward_lane(self):
        nav = self.nav
        original = nav.crossing

        def outbound(goal, heading):
            grid = nav.grid
            clearance = grid.clearance
            lateral = across(unit(heading))
            counts = {}

            def guarded(points):
                value = clearance(points)
                # Routes.crossing queries the terminal stance individually.
                # Its vectorized path, traffic and speed checks are unmodified.
                if np.ndim(points) != 1 or value < 0.34:
                    return value
                # Re-evaluate detections after each traffic exposure. Do not
                # constrain a crossing on the basis of an unseen destination.
                nearest = min(
                    nav.target("goal"),
                    key=lambda d: norm(goal[:2] - d["desk"][:2]),
                    default=None,
                )
                if nearest is None or norm(goal[:2] - nearest["desk"][:2]) > 2.15:
                    return value
                reason = landing_risk(points, value, nearest["desk"], lateral)
                if reason is None:
                    return value
                if not counts:
                    nav.recovery.append(
                        dict(
                            action="limit_loaded_landing",
                            t=round(self.r.d.time, 4),
                            first_candidate=points.tolist(),
                            receiver=nearest["desk"][:2],
                            measured_clearance_m=float(value),
                            rejected=counts,
                        )
                    )
                counts[reason] = counts.get(reason, 0) + 1
                return 0.0

            with patch.object(grid, "clearance", guarded):
                return original(goal, heading)

        # Scope the guard to this instance's outward crossing only. In
        # particular, it cannot constrain the unloaded return leg or alter
        # collision monitoring, task success criteria or the placement pose.
        with patch.object(nav, "crossing", outbound):
            return super().forward_lane()
