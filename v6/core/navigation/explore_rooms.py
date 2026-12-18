"""New fixture arrangements, for simulator initialization and offline audits only."""

from dataclasses import replace
from unittest.mock import patch

from v51 import rooms

# Fresh combinations of dividers, kitchen, study and lounge fixtures, on the
# same structural envelope. Each plan moves visual and collision geometry jointly.
P = rooms.PLANS
LAYOUTS = {
    9520: replace(
        P[0],
        name="东南厨房与角窗书房",
        kitchen=(3.09, -0.70, 90),
        dining=(-2.73, -2.10, 90),
        study=(-3.25, 5.48, -90),
        sofa=(3.11, 5.78, 0),
        coffee=(3.16, 4.27, 0),
        armchair=(1.74, 4.21, 8),
        walls=(
            (2.19, -2.89, 1.20, 90, 1.60, "oak"),
            (-2.64, -0.64, 0.4, 0, 2.4, "walnut"),
        ),
    ),
    9521: replace(
        P[2],
        name="胡桃木屏风与横厅",
        dining=(-2.54, -2.12, 3),
        kitchen=(2.85, 0.3, 0),
        study=(-3.76, 5.82, 0),
        sofa=(4.15, 4.80, -90),
        coffee=(2.81, 4.39, -90),
        walls=(
            (3.89, 2.235, 2.22, 0, 1.26, "walnut"),
            (-2.64, -0.64, 0.40, 0, 2.75, "oak"),
        ),
    ),
    9522: replace(
        P[3],
        name="侧向横厅与开放式餐区",
        dining=(-2.34, -2.12, 0),
        kitchen=(2.84, 0.03, 0),
        study=(-3.96, 5.40, 90),
        sofa=(1.97, 4.62, 90),
        coffee=(3.36, 4.53, 90),
        walls=((3.49, 2.235, 3.02, 0, 1.42, "sage"),),
    ),
}


def scene(seed):
    return patch.object(rooms, "PLANS", (LAYOUTS[seed],))


if __name__ == "__main__":
    from scripts.safety import guard
    from v5.test_rooms import links

    guard()
    for seed in LAYOUTS:
        with scene(seed):
            try:
                print(seed, links(rooms.model(seed, ["can"]), seed), flush=True)
            except Exception as exc:
                print(seed, exc, flush=True)
