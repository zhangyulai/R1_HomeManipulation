"""Repeat the ten-transfer experiment with a gradual unloading tail for round fruit."""

from argparse import ArgumentParser
from unittest.mock import patch
from controllers.gripper import CFG
from scripts.check_media import digest, require
from . import ten_record


class GentleFruitRelease(ten_record.ReturnMission):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        r = self.r
        force = r.grip.set_gripper_force

        def unload(side, limit):
            if r.phase == "RELEASE_CAN" and r.prop == "apple":
                # Softly approach zero load before the pads separate. Width
                # and arm references, contact checks and limits are unchanged.
                ratio = limit / CFG["force"]
                if 0 < ratio < 1:
                    limit = CFG["force"] * ratio**3
            return force(side, limit)

        r.grip.set_gripper_force = unload


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--name", default="gentle")
    a = p.parse_args()
    base = ten_record.signature

    def signed():
        return dict(base(), **{"v53/ten_gentle.py": digest("v53/ten_gentle.py")})

    with patch.multiple(ten_record, ReturnMission=GentleFruitRelease, signature=signed):
        row = ten_record.record(a.name)
    require(row["success"] and row["physics"]["success"], "delivery failed")


if __name__ == "__main__":
    main()
