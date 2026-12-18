"""Map frozen source identifiers and the required 8510 inputs to this release."""

from pathlib import Path

PACKAGES = {
    "v41": "grasp",
    "v5": "mapping",
    "v51": "localization",
    "v52": "navigation",
    "v53": "perception",
    "v54": "delivery",
}

INPUTS = {
    "outputs/reports/v51_holdout_plan.json": "starts.json",
    "outputs/reports/v51_map_8510.json": "survey_8510.json",
    "outputs/reports/v52_starts.json": "clutter_starts.json",
}


def physical(key):
    """Historical identifiers are immutable in the original experiment records."""
    if key.parts and key.parts[0] in PACKAGES:
        return Path("v6", "core", PACKAGES[key.parts[0]], *key.parts[1:])
    if key.as_posix() in INPUTS:
        return Path("assets", "v6", INPUTS[key.as_posix()])
    if key.parts[:3] == ("outputs", "maps", "v51_8510"):
        return Path("assets", "v6", "atlas_8510", *key.parts[3:])
    return key
