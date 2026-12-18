"""Maintain a current-session furniture layer from measured head-camera prefixes."""

import numpy as np
from .cloud import enhance


class Streaming:
    """Mixin for live survey/revisit missions. The motion planner still uses the grid."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.layer = []
        self.stream = []
        self.last_count = 0
        observe = self.nav.observe

        def sample(*a, **kw):
            result = observe(*a, **kw)
            self.refresh_inventory()
            return result

        self.nav.observe = sample

    def refresh_inventory(self, force=False):
        mem = self.nav.memory
        count = len(mem.clock)
        if count <= self.last_count or (not force and count - self.last_count < 8):
            return
        now = float(self.r.d.time)
        live = mem.export()
        clock = live["cloud_t"]
        if len(clock) == 0:
            return
        if float(clock.max()) > now + 0.001:
            raise ValueError("Future depth sample")
        raw = self.sem.result()
        records = enhance(**live, furniture=raw)
        self.layer = []
        for item in records:
            point = dict(item)
            if point.get("source") == "offline_cloud":
                point.update(source="running_cloud", t=now)
            self.layer.append(point)
        self.last_count = count
        self.stream.append(
            dict(
                t=now,
                views=count,
                latest_sample=float(clock.max()),
                points=len(clock),
                current=self.layer,
                raw=[x["label"] for x in raw],
            )
        )

    def finish(self, label):
        result = super().finish(label)
        self.refresh_inventory(force=True)
        return result

    def run(self):
        row = super().run()
        if self.stream:
            row["incremental_furniture"] = row["new_furniture"]
            row["new_furniture"] = self.layer
            if not row["map_loaded"]:
                row["furniture"] = self.layer
        row["inventory_frames"] = self.stream
        return row


def with_inventory(controller):
    class Active(Streaming, controller):
        pass

    return Active
