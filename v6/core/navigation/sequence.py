"""Reserve the short end of the measured receiver for the final, bulky delivery."""

from unittest.mock import patch
import numpy as np
from field import packing
from field.navigation import corner
from tasks.state_machine import Fault
from v5.navigation import norm
from .mission import Mission


def end_face(d):
    b = d["desk"]
    return dict(d, yaw=d["yaw"] + np.pi / 2, desk=[*b[:3], b[4], b[3]])


class Sequence(Mission):
    def forward_lane(self):
        super().forward_lane()
        if not self.last_side:
            return
        n, w, s = self.nav, self.walker, self.s
        s.begin("NAV_GOAL")
        _, seen = n.observe("receiver_entry")
        d = next((q for q in seen if q["kind"] == "goal"), None)
        if d is None:
            d = self.legs[-2]["goal"]
        self.current_end = end_face(d)
        half = d["desk"][3] / 2
        options = []
        for gap in (0.56, 0.62, 0.49, 0.70):
            a = corner(d, half + gap, -d["desk"][4] / 2 - 0.52)
            b = corner(d, half + gap, 0.08)
            clear = min(
                n.grid.clearance(
                    np.vstack([np.linspace(w.at[:2], a, 40), np.linspace(a, b, 40)])
                )
            )
            if clear > 0.315:
                options.append((min(clear, 0.46) - abs(gap - 0.56) * 0.24, a, b))
        if not options:
            raise Fault("end approach blocked")
        _, a, b = max(options, key=lambda x: x[0])
        self.legs[-1].update(flank=[a.tolist(), b.tolist()])
        yaw = d["yaw"] + np.pi / 2
        n.walk(np.r_[a, yaw])
        n.observe("check_flank")
        if min(n.grid.clearance(np.linspace(a, b, 42))) < 0.315:
            raise Fault("obstacle at table end")
        n.walk(np.r_[b, yaw])
        n.turn(d["yaw"] + np.pi)
        self.finish("measured free end of the receiving table reached")

    def deliver(self):
        self.last_side = len(self.order) >= 5 and self.r.cycle == len(self.order) - 1
        if not self.last_side:
            return super().deliver()
        original = packing.patches

        def end_patches(f, d, delivered):
            if norm(np.subtract(d["desk"][:2], self.current_end["desk"][:2])) > 0.18:
                return []
            face = end_face(d)
            # Use the front measurement when the side view truncates a long edge.
            if abs(face["desk"][4] - self.current_end["desk"][4]) > 0.015:
                face = self.current_end
            return original(f, face, delivered)

        def end_rank(choices, remaining, side, reach, previous):
            return sorted(
                choices, key=lambda v: abs(v[3] - 0.10) + 0.45 * abs(v[2] - 0.07)
            )

        with patch.multiple(packing, patches=end_patches, rank=end_rank):
            super().deliver()
        self.legs[-1]["receiver_edge"] = "short end"
