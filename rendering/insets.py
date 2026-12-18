"""Compose the three synchronized onboard feeds onto the rendered tracking shot."""

from contextlib import ExitStack
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFilter
from rendering.multiview import PANELS, frames
from rendering.player import Player
from rendering.renderer import Film, FPS, digest, font

# Leave the grasp and placement in the central three quarters of the main shot.
WIDTH, HEIGHT = 384, 216
MARGIN, GAP = 28, 12
SLOTS = [
    (
        stem,
        camera,
        title,
        (1920 - MARGIN - WIDTH, 1080 - MARGIN - HEIGHT - (2 - i) * (HEIGHT + GAP)),
        (WIDTH, HEIGHT),
    )
    for i, (stem, camera, title, _, _) in enumerate(PANELS)
]
PAD = 9


@lru_cache(None)
def trim(title):
    # Precompute alpha and artwork. Source pixels retain their full field of view.
    w, h = WIDTH + PAD * 2, HEIGHT + PAD * 2
    border = Image.new("RGBA", (w, h))
    inner = (PAD, PAD, w - PAD - 1, h - PAD - 1)
    pen = ImageDraw.Draw(border)
    pen.rounded_rectangle((PAD - 2, PAD - 1, w - PAD + 1, h - PAD + 3), 10, fill=(4, 12, 15, 196))
    border = border.filter(ImageFilter.GaussianBlur(3.5))
    pen = ImageDraw.Draw(border)
    pen.rounded_rectangle(
        (PAD - 2, PAD - 2, w - PAD + 1, h - PAD + 1), 10, fill=(227, 237, 236, 220)
    )
    pen.rounded_rectangle(inner, 8, fill=(0, 0, 0, 0))
    # Use one small corner for the camera label, leaving the gripper visible.
    f = font(15, True)
    bar = (PAD + 8, PAD + 8, PAD + 41 + round(f.getlength(title)), PAD + 35)
    pen.rounded_rectangle(bar, 6, fill=(7, 22, 29, 204))
    pen.ellipse((PAD + 17, PAD + 18, PAD + 23, PAD + 24), fill=(104, 246, 207, 255))
    pen.text((PAD + 30, PAD + 21), title, font=f, fill="#ffffff", anchor="lm")
    mask = Image.new("L", (WIDTH, HEIGHT))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, WIDTH - 1, HEIGHT - 1), 8, fill=255)
    return border, mask


def layout():
    return [
        dict(camera=camera, xy=list(pos), size=list(size), label=title)
        for _, camera, title, pos, size in SLOTS
    ]


def overlay(main, images):
    image = Image.fromarray(main)
    for rgb, (_, _, title, (x, y), size) in zip(images, SLOTS, strict=True):
        if rgb.shape != (size[1], size[0], 3):
            raise ValueError("Incorrect onboard frame dimensions")
        edge, mask = trim(title)
        image.paste(Image.fromarray(rgb), (x, y), mask)
        image.paste(edge, (x - PAD, y - PAD), edge)
    return image


def record():
    with Player() as player, Film("10_final_demo", "demo", "film") as out, ExitStack() as stack:
        count = round(player.end * FPS) + 1
        readers = [stack.enter_context(frames(slot, out.info, count)) for slot in SLOTS]
        out.info["inputs"] = [slot[0] for slot in SLOTS]
        out.info["input_sha256"] = {
            n: digest(f"outputs/videos/{n}.mp4") for n in out.info["inputs"]
        }
        out.info["insets"] = layout()
        for i in range(count):
            t = min(i / FPS, player.end)
            out.write(overlay(player.frame(t, "film"), [read() for read in readers]))
