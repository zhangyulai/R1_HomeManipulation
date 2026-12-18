"""Constrain the existing visual reach search, including all retries."""

from scripts.safety import inside
from scripts.check_media import digest
from autonomy.benchmark import digest as canonical


def select(task, requested):
    if requested == "auto":
        return
    if requested not in ("left", "right"):
        raise ValueError("invalid arm")
    search = task.vision.choose

    def choose(m, seen, side=None, previous=None):
        if side and side != requested:
            raise ValueError("unexpected change of arm")
        return search(m, seen, requested, previous)

    task.vision.choose = choose


def signed(version, arm):
    return (
        version
        if arm == "auto"
        else canonical([version, arm, digest(inside("v41/hand.py"))])
    )
