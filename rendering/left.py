"""Render the onboard left wrist from the same physical trace as views 08 and 12."""

from rendering.renderer import single
from scripts.safety import guard


def main():
    guard()
    single("13_left_wrist", "demo", "left_wrist_camera")


if __name__ == "__main__":
    main()
