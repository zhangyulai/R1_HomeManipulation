"""Multi-delivery controller revision. Evaluated separately from frozen V4.

Each free patch is verified against an actual RGB-D frame. Reserve lateral
space for remaining payloads before committing the first one. After returning
to the table reobserve the entire surface, never assume a reservation is free.
"""

import hashlib
import numpy as np
from controllers.locomotion import rot
from scripts.safety import inside
from tasks.state_machine import Fault
from whole_table.planning import folded
from .mission import Mission
from .navigation import corner, norm, NORTH
from .planes import free_slots
from .evaluation import signature as frozen_signature


def signature():
    return hashlib.sha256(
        frozen_signature().encode() + inside("field/packing.py").read_bytes()
    ).hexdigest()


def capacity(centers, x, gap=0.200):
    # With one common interval radius, repeatedly selecting the leftmost
    # available interval maximizes the number of additional reservations.
    last = -np.inf
    reserved = []
    for u in sorted(set(centers)):
        if abs(u - x) >= gap - 1e-6 and u - last >= gap - 1e-6:
            last = u
            reserved.append(u)
    return reserved


def patches(frame, d, delivered):
    b = d["desk"]
    choices = []
    # 70–110 mm from the edge, with the same 120 mm visible obstacle
    # exclusion, 180 mm inter-object distance and support tests as V4.
    for inset in (0.070, 0.090, 0.110):
        for u in free_slots(frame, b, inset, d["yaw"]):
            xy = corner(d, u - b[0], inset - b[4] * 0.5)
            if all(norm(xy - p[:2]) >= 0.18 for p in delivered):
                choices.append((d, xy, inset, u - b[0]))
    return choices


def rank(choices, remaining, side, reach, previous):
    centers = [u for _, _, _, u in choices]
    sign = 1 if side == "left" else -1

    def key(v):
        d, xy, inset, u = v
        capacity_left = len(capacity(centers, u))
        # Maximize future availability, keep the working arm facing away
        # from the side wall, and allow extra registration margin for visits.
        nearest = min([norm(xy - p[:2]) for p in previous] + [0.24])
        cost = (
            0.34 * abs(u)
            + 0.22 * abs(u + 0.20 * sign)
            + 0.28 * abs(inset - (reach - 0.31))
            - 1.15 * nearest
        )
        return -min(remaining, capacity_left), round(cost, 7)

    return sorted(choices, key=key)


class PackingMission(Mission):
    def deliver(self):
        self.forward_lane()
        r, s, w, v, n = self.r, self.s, self.walker, self.vision, self.nav
        s.begin("SURVEY_B")
        reach = {"apple": 0.382, "cup": 0.400}.get(r.prop, 0.42)
        remaining = len(self.order) - r.cycle - 1
        best = []
        budget = -1
        for pitch, yaw in [(0.14, 0.0), (0.23, -0.245), (0.23, 0.245), (0.35, 0.0)]:
            q = r.q.copy()
            q[35:37] = [pitch, yaw]
            r.move(q, 0.56, r.phase)
            f, observed = n.observe("place_scan")
            for d in observed:
                if d["kind"] != "goal" or norm(w.at[:2] - d["desk"][:2]) > 2.15:
                    continue
                choices = rank(
                    patches(f, d, self.deliveries),
                    remaining,
                    r.side,
                    reach,
                    self.deliveries,
                )
                if not choices:
                    continue
                future = capacity([a[-1] for a in choices], choices[0][-1])
                if len(future) > budget:
                    best = choices
                    budget = len(future)
            if budget >= remaining:
                break
        if not best:
            raise Fault("no supported placement patch after multiple elevations")
        table, xy, inset, u = best[0]
        v.frames["B"] = table
        sign = 1 if r.side == "left" else -1
        yaw = NORTH + table["yaw"]
        dock = np.r_[xy - rot(yaw) @ [reach, sign * 0.2], yaw]
        dst = np.r_[xy, table["desk"][2] + self.skill.height / 2]
        self.legs[-1].update(
            reservations=capacity([a[-1] for a in best], u), inset_m=inset
        )
        self.finish("measured support and future workspace")
        s.begin("ALIGN_TABLE_B")
        n.grid.record(r.d.time, [w.at[:2], dock[:2]])
        n.walk(dock)
        r.move(folded(r.arm, dock), 0.72, r.phase)
        r.hold(0.36, r.phase)
        self.finish("dock aligned with measured edge")
        self.skill.b = dock
        self.skill.destination = v.destination = dst
        self.skill.place()
        r.delivered[r.can] = (r.cq, dst)
        self.deliveries.append(dst.copy())
        self.legs[-1].update(
            goal=table,
            place=dock,
            destination=dst,
            open_slots=len(best),
            placement_mm=1000 * norm(r.canpos - dst),
        )
