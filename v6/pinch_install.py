"""Optional V6 per-step finger drive for one-shot missions.

Call attach(task) once before task.run(). Existing failed-closure injection
requests a completely open gripper and is intentionally honored. Diagnostic
contacts are read-only. Neither contact switches nor poses feed back to PD.
"""

from scripts.check_media import require
from v54.unload import PROFILE
from .pinch import pinch


def attach(task):
    r = task.r
    g = r.grip
    original = g.drive
    require(abs(r.m.opt.timestep - 0.002) < 1e-12, "unsupported clock")
    require(not hasattr(task, "finger_tests"), "already attached")
    tables = {r.m.geom("table_" + s).id for s in "ABC"}
    checks = task.finger_tests = []

    def motor():
        name = r.phase
        if name not in {"CLOSE_GRIPPER", "RELEASE_CAN"}:
            return original()
        closing = name == "CLOSE_GRIPPER"
        start = task.s.events[-1]["start"]
        k = round((r.d.time - start) * 500)
        if k == 0:
            checks.append(
                dict(
                    phase=name,
                    start=start,
                    label=r.prop,
                    side=r.side,
                    count=0,
                    missing=[],
                    open_fault=closing and task.skill.closed >= 0.0839,
                )
            )
        rec = checks[-1]
        require(rec["count"] == k and rec["phase"] == name, "incomplete finger monitor")
        rec["count"] += 1
        contacts = {
            int(b if a == r.can else a) for a, b in r.d.contact.geom if r.can in (a, b)
        }
        if not contacts.intersection(tables) and not (
            closing and set(g.pad[r.side]).issubset(contacts)
        ):
            rec["missing"].append(k)
        if closing:
            if not rec["open_fault"]:
                pinch(g, r.side, r.prop, k)
        elif r.prop == "apple":
            PROFILE.apply(g, r.side, k)
        return original()

    g.drive = motor
    return task
