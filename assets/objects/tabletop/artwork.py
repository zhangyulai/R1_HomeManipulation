"""Offline construction of original packaging and meshes. Run via python -m assets.objects.tabletop.artwork."""

from math import pi, cos, sin
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.safety import inside


def emit(name, data):
    dst = inside("assets/objects/tabletop/" + name)
    if dst.is_file():
        if dst.read_bytes() != data:
            raise FileExistsError(dst)
    else:
        dst.write_bytes(data)


def png(name, im):
    from io import BytesIO

    dst = BytesIO()
    im.save(dst, format="PNG")
    emit(name + ".png", dst.getvalue())


def mesh(name, v, t, tri):
    out = ["# Model coordinates in metres"]
    out.extend("v %.8f %.8f %.8f" % tuple(np.multiply(p, 0.001)) for p in v)
    out.extend("vt %.7f %.7f" % tuple(p) for p in t)
    out.extend("f " + " ".join(f"{i+1}/{i+1}" for i in f) for f in tri)
    emit(name + ".obj", ("\n".join(out) + "\n").encode())


def revolve(name, profile, low, high, n=80):
    v, t, tri = [], [], []
    m = n + 1
    for j, (r, z) in enumerate(profile):
        for i in range(m):
            a = 2 * pi * i / n - 5 * pi / 6
            if name == "apple":
                b = (max(abs(z) - 8, 0) / 21) ** 3
                r1 = r * (1 + 0.03 * b * cos(5 * a))
                z1 = z * (1 + 0.036 * b * sin(r * 0.115) * cos(5 * a)) if z > 0 else z
            elif name == "cap":
                r1 = r + (0.33 if i % 2 and z < 73 else 0)
                z1 = z
            else:
                r1, z1 = r, z
            v.append((r1 * cos(a), r1 * sin(a), z1))
            t.append((i / n, (z - low) / (high - low)))
            if i == n or not j:
                continue
            k = (j - 1) * m + i
            tri.extend([(k, k + 1, k + m), (k + 1, k + 1 + m, k + m)])
    end = (len(profile) - 1) * m
    for i in range(1, n - 1):
        tri.extend([(0, i + 1, i), (end, end + i, end + i + 1)])
    mesh(name, v, t, tri)


def write(d, x, y, s, size, color, face="Sans-Bold"):
    f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVu" + face + ".ttf", size)
    d.text((x, y), s, font=f, anchor="mm", fill=color)


def bottle():
    profile = [(23, -74), (27, -73.6), (29, -72), (30.8, -69), (31, -66)]
    for base in (-64, -54, -44, -34, 26, 33):
        profile.extend([(31, base), (30, base + 1.4), (30, base + 2.2), (31, base + 3.6)])
    profile.extend(
        [
            (30.5, 39),
            (29, 42),
            (27, 45),
            (20, 50),
            (15.3, 54),
            (14.3, 56),
            (14.3, 57.2),
            (17, 57.4),
            (17, 58.3),
            (14.2, 58.9),
            (14.2, 64),
        ]
    )
    revolve("bottle", profile, -75, 75)
    revolve(
        "cap",
        [
            (15, 60),
            (15.8, 60.5),
            (15.8, 62),
            (15.15, 62.1),
            (15.15, 62.5),
            (15.9, 62.9),
            (15.9, 72.6),
            (15.5, 73.5),
            (14.5, 74),
        ],
        59,
        75,
        128,
    )
    w, h = 1620, 1200
    y, x = np.mgrid[:h, :w]
    light = (
        0.91
        + 0.064 * np.cos(x * 2 * pi / 99)
        + 0.025 * np.sin(x * 2 * pi / 50)
        + 0.03 * np.sin(0.15 * y)
    )
    rgb = light[:, :, None] * np.array([48, 158, 250])
    im = Image.fromarray(np.uint8(rgb.clip(0, 255)))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 393, w, 842), "#1965ec")
    d.line((0, 396, w, 396), "#cdfbff", 5)
    d.line((0, 837, w, 837), "#bcffff", 5)
    for i in range(3):
        cx = 270 + i * 540
        for h0, ink in ((0, "#ecffff"), (14, "#82e2ff"), (35, "#339bff")):
            pts = [
                (-210, 514),
                (-103, 445),
                (-46, 479),
                (17, 409),
                (76, 468),
                (102, 450),
                (200, 514),
            ]
            d.polygon([(cx + a, min(b + h0, 514)) for a, b in pts], ink)
        write(d, cx, 593, "FLOE", 124, "white")
        write(d, cx, 674, "M I N E R A L    W A T E R", 24, "#ecffff")
        write(d, cx, 737, "250 mL", 26, "#e3ffff")
    for y0, ink in ((783, "#34a4fe"), (809, "#66e0ff")):
        d.polygon(
            [(j, y0 + 18 * sin(j * pi / 135) + 8 * cos(j * pi / 270)) for j in range(w)]
            + [(w, 833), (0, 833)],
            ink,
        )
    png("bottle", im)


def coffee():
    # Gentle waist at foot, straight walls throughout the gripping zone.
    revolve(
        "cup",
        [
            (24, -50),
            (27, -49.5),
            (29, -48.6),
            (32, -45.5),
            (33, -42.5),
            (34, -36),
            (34, 46.8),
            (33.7, 48.9),
            (33, 49.7),
            (32.3, 49.96),
            (31, 49.66),
            (30.8, 49.02),
            (30.4, 47.5),
            (30.3, 39.8),
            (30, 33.2),
        ],
        -51,
        51,
    )
    im = Image.new("RGB", (1620, 816), "#ff7215")
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 1620, 20), "#ffebc2")
    d.line((0, 36, 1620, 36), "#ffa43b", 5)
    d.line((0, 732, 1620, 732), "#ff9a3a", 6)
    for x in (270, 810, 1350):
        d.ellipse((x - 66, 199, x + 66, 331), "#ffdd86")
        d.arc((x - 29, 230, x + 29, 298), 0, 360, "#aa4418", 15)
        d.line([(x + 4, 242), (x - 5, 276), (x, 295)], "#aa4418", 6)
        write(d, x, 410, "ROAST", 89, "#fff7d8", "Serif-Bold")
        write(d, x, 495, "C O F F E E", 36, "#ffe8a4")
        d.line((x - 46, 579, x + 46, 579), "#fff5cb", 5)
    png("cup", im)
    # Espresso surface with a foamy rosetta.
    rng = np.random.default_rng(137)
    y, x = np.mgrid[-256:256, -256:256]
    r = np.hypot(x, y)
    fade = np.clip((r - 204) / 35, 0, 1) + 0.05 * np.sin(0.05 * r + np.arctan2(y, x) * 2)
    pix = (
        np.array([95, 41, 26])
        + fade[..., None] * np.array([109, 80, 47])
        + rng.normal(0, 4, (512, 512, 1))
    )
    im = Image.fromarray(np.uint8(pix.clip(0, 255)))
    d = ImageDraw.Draw(im)
    for j in range(13):
        yy = 145 + j * 15
        r = 130 * sin((j + 1) * pi / 14) ** 0.6
        d.arc((256 - r, yy - 87, 256 + r, yy + 47), -18, 198, "#ffdeb0", 11)
    d.line((256, 115, 256, 396), "#ffdeb0", 9)
    png("coffee", im)
    v = []
    t = []
    tri = []
    n = 80
    for h in (36, 41):
        for i in range(n):
            a = 2 * pi * i / n
            v.append((30.7 * cos(a), 30.7 * sin(a), h))
            t.append((0.5 + 0.49 * cos(a), 0.5 + 0.49 * sin(a)))
    for i in range(1, n - 1):
        tri.extend([(0, i + 1, i), (n, n + i, n + i + 1)])
    for i in range(n):
        j = (i + 1) % n
        tri.extend([(i, j, n + i), (j, j + n, n + i)])
    mesh("coffee", v, t, tri)


def apple():
    revolve(
        "apple",
        [
            (1, -25),
            (7, -27),
            (11, -29),
            (15, -29),
            (18, -28.1),
            (21, -27),
            (24, -25),
            (27, -22),
            (30, -17),
            (32.3, -12),
            (34, -8),
            (34, 0),
            (34, 8),
            (33, 13),
            (31.5, 17.8),
            (29.6, 21.6),
            (27, 24.8),
            (24, 27),
            (20, 28.5),
            (16, 28.8),
            (12, 28.3),
            (8, 26.9),
            (4, 23.8),
            (1, 21),
        ],
        -30,
        30,
    )
    rng = np.random.default_rng(18)
    y, x = np.mgrid[:480, :1440]
    light = (
        0.08 * np.sin(x * 0.057) + 0.035 * np.sin(x * 0.019 + y * 0.02) + 0.1 * np.sin(y * 0.014)
    )
    color = (
        np.array([112, 195, 19])
        + light[..., None] * [140, 80, 25]
        + rng.normal(0, 4, (480, 1440, 1))
    )
    im = Image.fromarray(np.uint8(color.clip(0, 255)))
    d = ImageDraw.Draw(im)
    for x, y in rng.integers([0, 0], [1440, 480], (1330, 2)):
        d.ellipse((x - 1, y - 1, x + 1, y + 1), "#c3e369")
    png("apple", im)


def box():
    im = Image.new("RGB", (768, 1434), "#9034cd")
    d = ImageDraw.Draw(im)
    ink = "#ffde8b"
    for k in (28, 45, 1389, 1405):
        d.line((0, k, 768, k), ink, 6)
    d.rectangle((558, 0, 653, 1434), "#ecad52")
    d.rectangle((570, 0, 641, 1434), ink)
    write(d, 280, 217, "THE  TEA  ROOM", 38, ink)
    write(d, 280, 452, "IRIS", 174, "#fffcf0", "Serif")
    write(d, 280, 604, "V I O L E T   T E A", 37, ink)
    for ang in np.arange(6) * pi / 3:
        x, y = 280 + 68 * cos(ang), 887 + 68 * sin(ang)
        d.ellipse((x - 49, y - 49, x + 49, y + 49), "#dba8fa")
    d.ellipse((232, 839, 328, 935), ink)
    write(d, 280, 1217, "18   S A C H E T S", 34, "white")
    png("box", im)
    v = []
    t = []
    tri = []
    for i in range(4):
        a = i * pi / 2
        for x, z in [(-30, -56), (30, -56), (30, 56), (-30, 56)]:
            v.append((x * cos(a) + 30 * sin(a), x * sin(a) - 30 * cos(a), z))
        t.extend([(0, 0), (1, 0), (1, 1), (0, 1)])
        k = i * 4
        tri.extend([(k, k + 1, k + 2), (k, k + 2, k + 3)])
    tri.extend([(12, 8, 4), (12, 4, 0), (3, 7, 11), (3, 11, 15)])
    mesh("box", v, t, tri)


if __name__ == "__main__":
    bottle()
    coffee()
    apple()
    box()
