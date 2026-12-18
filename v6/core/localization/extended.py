"""Extra views selected from the measured counter gap and free receiver flanks."""

import argparse
from unittest.mock import patch
from . import survey
from .deeper import extend
from vision.yolo import Detector
from scripts.safety import guard


class Extended(survey.Survey):
    def finish(self, label):
        if label == "completed active survey":
            extend(self, "kitchen")
        if label == "lounge survey":
            extend(self, "lounge")
        super().finish(label)


def main():
    guard()
    p = argparse.ArgumentParser()
    p.add_argument("seeds", nargs="+", type=int)
    p.add_argument("--demo", action="store_true")
    o = p.parse_args()
    if o.demo and o.seeds != [8510]:
        p.error("Recorded tour uses 8510")
    net = Detector()
    with patch.object(survey, "Survey", Extended):
        for seed in o.seeds:
            survey.build(seed, net, o.demo, "explore" if o.demo else f"tour_{seed}")


if __name__ == "__main__":
    main()
