"""Re-use the V2.1 RGB-D estimators in translated *measured* tabletop frames."""

from dataclasses import replace
import numpy as np
from whole_table.skills import Perception, Transfer
from whole_table.survey import survey, wrist
from whole_table.planning import candidates, folded
from whole_table.protection import screen
from simulation.scene_builder import TASK
from tasks.state_machine import Fault
from .mapping import norm


class Observer(Perception):
    def __init__(self, m, net, name, archive=False):
        super().__init__(m, net, archive)
        self.name = name
        self.frames = {}
        self.memory = {}

    def offset(self, table):
        return np.r_[
            np.subtract(TASK["table_" + table][:2], self.frames[table][:2]), 0.0
        ]

    def identify(self, f, table="A"):
        offset = self.offset(table)
        hits = survey(replace(f, origin=f.origin + offset), self.net, table)
        for hit in hits:
            hit["xyz"] = (hit["xyz"] - offset).tolist()
            self.memory[hit["name"]] = hit
        self.events[-1].setdefault("objects", []).extend(hits)
        return hits

    def scan(self, d, stage, table="A"):
        return self.identify(self.observe(d, "head", stage), table)

    def wrist(self, d, side, prior, stage):
        f = self.observe(d, side + "_wrist", stage)
        shift = self.offset("A")
        xyz = (
            wrist(
                replace(f, origin=f.origin + shift),
                self.name,
                prior + shift,
                self.hit["yaw"],
            )
            - shift
        )
        self.events[-1]["xyz"] = xyz.tolist()
        return xyz

    def choose(self, m, scene, preferred=None, previous=None):
        offset = self.offset("A")

        def local(hit):
            return dict(hit, xyz=(hit["xyz"] + offset).tolist())

        options = candidates(m, local(self.hit), [local(h) for h in scene])
        # Both kitchen counters are serviced from the aisle to their west.
        # Restrict the search to that face, still optimizing hand, yaw and stance.
        if previous is not None:
            options.sort(
                key=lambda p: norm(p["station"][:2] - offset[:2] - previous[:2]) < 0.03
            )
        for plan in options:
            if plan["edge"] != "west" or (preferred and plan["side"] != preferred):
                continue
            plan["station"][:2] = (plan["station"][:2] - offset[:2]).tolist()
            # Raise parked estimates by 1 mm in the isolated reach check so
            # support contacts on either counter do not mask gripper collisions.
            obstacles = [
                dict(h, xyz=(np.asarray(h["xyz"]) + [0, 0, 0.001]).tolist())
                for h in scene
            ]
            if screen(m, self.hit, obstacles, plan) is None:
                return plan
        raise Fault("no reachable collision-free candidate")


class ActiveTransfer(Transfer):
    """After a supported miss, retreat, rescan and walk to a new grasp pose."""

    def __init__(self, task, plan):
        super().__init__(task.r, task.s, task.vision, plan, np.zeros(3))
        self.task = task
        self.destination = self.vision.destination = None

    def safe_retreat(self):
        super().safe_retreat()
        t = self.task
        old = self.dock.copy()
        t.align_retry(self)
        self.retries[-1].update(
            old_station=old.tolist(), new_station=self.dock.tolist()
        )
