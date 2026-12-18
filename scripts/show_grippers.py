"""Native MuJoCo, both Dex1-1 grippers, real-time and synchronized detail views."""

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from controllers.locomotion import Walk
from controllers.gripper import Grippers
from controllers.whole_body import WholeBody
from scripts.safety import inside

SIDES = ("left", "right")
FPS = 30
SECONDS = 8


def studio():
    xml = inside("assets/robots/r1/r1.xml")
    root = ET.parse(xml).getroot()
    c = root.find("compiler")
    c.set("meshdir", str(inside(xml.parent / c.get("meshdir"))))
    root.find("option").set("impratio", "30")
    ET.SubElement(root, "statistic", center="0 0 .6", extent="1.6", meansize=".05")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1920", offheight="1080", fovy="32")
    ET.SubElement(
        visual, "quality", offsamples="4", shadowsize="4096", numslices="30", numstacks="16"
    )
    ET.SubElement(
        visual, "headlight", ambient=".33 .35 .38", diffuse=".19 .19 .19", specular=".09 .09 .09"
    )
    ET.SubElement(
        visual,
        "map",
        znear=".003",
        zfar="50",
        shadowclip="3.5",
        shadowscale="1.3",
        fogstart="1.84",
        fogend="4.3",
    )
    ET.SubElement(visual, "rgba", fog=".56 .64 .71 1")
    asset = root.find("asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".33 .42 .56",
        rgb2=".56 .64 .71",
        width="512",
        height="3072",
    )
    world = root.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        type="plane",
        name="floor",
        size="50 50 .1",
        rgba=".53 .56 .59 1",
        friction="1 .006 .0001",
        solref=".006 1",
        solimp=".97 .999 .001",
    )
    for pos, axis in [("-5.7 0 0", "0 1 0 0 0 1"), ("0 5.7 0", "1 0 0 0 0 1")]:
        ET.SubElement(
            world,
            "geom",
            type="plane",
            size="8 8 .2",
            pos=pos,
            xyaxes=axis,
            contype="0",
            conaffinity="0",
            rgba=".53 .56 .59 1",
        )
    for pos, vec, power, specular, cast in [
        ("1.7 -1.8 2.8", "-.6 .63 -1", ".48 .46 .43", ".32 .30 .28", "true"),
        ("1.0 2.2 1.6", "-.5 -1 -.57", ".19 .20 .22", ".15 .17 .18", "false"),
        ("-1.6 .45 2", "1 -.27 -.55", ".29 .33 .40", ".29 .35 .38", "false"),
    ]:
        ET.SubElement(
            world,
            "light",
            type="directional",
            pos=pos,
            dir=vec,
            diffuse=power,
            specular=specular,
            castshadow=cast,
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def target(t):
    knots = [0.0, 0.45, 1.25, 1.7, 2.5, 2.9, 3.7, 4.1, 4.9, 5.4, 6.22, 6.82, 7.58, 8.0]
    left = [85, 85, 0, 0, 0, 0, 85, 85, 85, 85, 0, 0, 85, 85]
    right = [85, 85, 85, 85, 0, 0, 0, 0, 85, 85, 0, 0, 85, 85]
    i = np.clip(np.searchsorted(knots, t), 1, len(knots) - 1)
    phase = (t - knots[i - 1]) / (knots[i] - knots[i - 1])
    z = phase**3 * (10 - 15 * phase + 6 * phase**2)
    return np.array([(1 - z) * a[i - 1] + z * a[i] for a in (left, right)]) * 0.001


def test(m):
    d = mj.MjData(m)
    upper = np.array(
        [0.0, 0.0, -0.55, 0.42, -0.15, 0.43, -0.46, -0.55, -0.42, 0.15, 0.43, 0.46, 0.19, 0.0]
    )
    q = Walk(m, [0.0, 0.0, 0.0], [0.25, 0.0, 0.0], upper=upper).q[0].copy()
    ids = m.jnt_qposadr[m.actuator_trnid[26:, 0]]
    q[ids] = 0.0425
    d.qpos[:] = q
    mj.mj_forward(m, d)
    g = Grippers(m, d)
    c = WholeBody(m)
    # Match the commanded base and lower-body accelerations in double support.
    c.freq[:18] = 33.0
    zero = np.zeros(36)
    records = []
    for i in range(round(SECONDS / m.opt.timestep)):
        requested = target(i * m.opt.timestep)
        mj.mj_step1(m, d)
        c.torque(d, q, zero, zero, 0.5)
        for s, v in zip(SIDES, requested):
            g.set_gripper_width(s, v)
        g.drive()
        mj.mj_step2(m, d)
        widths = [g.get_gripper_width(s) for s in SIDES]
        contacts = {m.geom(int(geom)).name for row in d.contact for geom in row.geom}
        both = all(s + "_foot" in contacts for s in SIDES)
        records.append(
            (
                d.time,
                d.qpos.copy(),
                d.ctrl.copy(),
                widths,
                requested,
                both,
                d.xmat[1, 8],
                d.ncon - sum(m.geom("floor").id in collision.geom for collision in d.contact),
            )
        )
        assert not np.any(d.warning.number)
        assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
    data = {
        name: np.asarray(v)
        for name, v in zip(
            ("time", "qpos", "ctrl", "width", "target", "feet", "up", "unexpected"), zip(*records)
        )
    }
    summary = dict(
        seconds=d.time,
        substeps=len(records),
        floating_root=m.jnt_type[0].item() == mj.mjtJoint.mjJNT_FREE,
        min_pelvis_up=float(data["up"].min()),
        pelvis_height_range=[float(v(data["qpos"][:, 2])) for v in (np.min, np.max)],
        bilateral_support_fraction=float(data["feet"].mean()),
        max_nonfloor_contact_count=int(data["unexpected"].max()),
        peak_finger_force_N=float(abs(data["ctrl"][:, 26:]).max()),
        width_rms_error_mm=(
            1000 * np.mean((data["target"] - data["width"]) ** 2, axis=0) ** 0.5
        ).tolist(),
        max_pair_mismatch_mm=(
            1000
            * np.abs(np.diff(data["qpos"][:, ids].reshape(len(records), 2, 2), axis=-1)).max(
                axis=0
            )[:, 0]
        ).tolist(),
        min_width_mm=(1000 * data["width"].min(axis=0)).tolist(),
        max_width_mm=(1000 * data["width"].max(axis=0)).tolist(),
        checks_mm={
            str(t): np.round(data["width"][round(t / m.opt.timestep) - 1] * 1000, 4).tolist()
            for t in (1.65, 2.8, 4.0, 5.27, 6.6, 7.95)
        },
    )
    print(json.dumps(summary, indent=2))
    assert summary["min_pelvis_up"] > 0.99 and summary["bilateral_support_fraction"] > 0.95
    assert not summary["max_nonfloor_contact_count"]
    assert np.allclose(
        list(summary["checks_mm"].values()),
        [[0, 85], [0, 0], [85, 0], [85, 85], [0, 0], [85, 85]],
        atol=0.4,
    )
    inside("outputs/reports/robot_grippers.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(inside("outputs/traces/gripper_test.npz"), **data)
    return data


def camera(target, dist, azim, elevation):
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.lookat[:] = target
    cam.distance = dist
    cam.azimuth = azim
    cam.elevation = elevation
    return cam


def product_views(m, d):
    shots = [
        ("07_r1_front", camera([0.02, 0, 0.595], 2.60, 180, -5.5)),
        ("08_r1_side", camera([0.135, 0, 0.595], 2.60, 90, -5.5)),
        (
            "09_gripper_detail",
            camera(d.site("right_gripper_tcp").xpos + [-0.06, 0.0, 0.0], 0.36, 114, -65),
        ),
    ]
    with mj.Renderer(m, width=1920, height=1080, max_geom=600) as render:
        for name, cam in shots:
            render.update_scene(d, camera=cam)
            render.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
            frame = Image.fromarray(render.render())
            frame.save(inside("outputs/images/" + name + ".png"))


def overlay(frame, width):
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img, "RGBA")
    font = lambda name, size: ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans" + name + ".ttf", size
    )
    dark = (16, 31, 44, 220)
    pale = "#f6fafc"
    cyan = "#91d8e0"
    draw.rectangle((810, 0, 817, 1080), fill=pale)
    draw.rectangle((814, 537, 1920, 542), fill=pale)
    draw.rounded_rectangle((28, 26, 335, 98), 15, fill=dark)
    draw.text((49, 39), "UNITREE  R1   /   26 DOF", font=font("-Bold", 19), fill=pale)
    draw.text((49, 66), "DUAL GRIPPERS      DEX1-1", font=font("-Bold", 15), fill=cyan)
    for i, (name, v) in enumerate(zip(("LEFT", "RIGHT"), width)):
        y = 540 * i
        draw.rounded_rectangle((846, y + 26, 1095, y + 97), 15, fill=dark)
        draw.text((863, y + 40), name, font=font("-Bold", 17), fill=cyan)
        draw.text((938, y + 35), f"{max(0.,v)*1000:4.1f} mm", font=font("-Bold", 24), fill=pale)
        draw.rounded_rectangle((864, y + 75, 1077, y + 81), 3, fill=(81, 106, 123, 240))
        x = 864 + int(213 * np.clip(v / 0.085, 0, 1))
        if x > 864:
            draw.rounded_rectangle((864, y + 75, x, y + 81), 3, fill=cyan)
    return img


def panels(m, d, ctx, scene, opt, frame, angle):
    offset = -4.5 + 8.5 * np.cos(angle)
    parts = [(mj.MjrRect(0, 0, 814, 1080), camera([0.05, 0, 0.60], 2.72, 180 + offset, -6))]
    for i, s in enumerate(SIDES):
        sign = 1 if i == 0 else -1
        center = d.site(s + "_gripper_tcp").xpos + [-0.045, 0.0, 0.0]
        parts.append(
            (
                mj.MjrRect(814, 540 * (1 - i), 1106, 540),
                camera(center, 0.362, 180 + sign * (67 + offset), -67.0),
            )
        )
    for r, cam in parts:
        mj.mjv_updateScene(m, d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, scene)
        scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
        mj.mjr_render(r, scene, ctx)
    mj.mjr_readPixels(frame, None, mj.MjrRect(0, 0, 1920, 1080), ctx)
    return frame[::-1]


def movie(m, d, data, preview=False):
    gl = mj.GLContext(1920, 1080)
    gl.make_current()
    ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100)
    mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
    sc = mj.MjvScene(m, maxgeom=600)
    opt = mj.MjvOption()
    frame = np.empty((1080, 1920, 3), dtype=np.uint8)
    dst = inside("outputs/videos/02_gripper_test.mp4")
    tmp = inside("outputs/videos/02_gripper_test.partial.mp4")
    try:
        if preview:
            x = panels(m, d, ctx, sc, opt, frame, 0.0)
            overlay(x, data["width"][0]).save(inside(".tmp/panel_preview.png"))
            return
        with subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1920x1080",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-preset",
                "veryfast",
                "-threads",
                "3",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp),
            ],
            stdin=subprocess.PIPE,
        ) as enc:
            for i in range(FPS * SECONDS):
                index = max(0, round(i / FPS / m.opt.timestep) - 1)
                d.qpos[:] = data["qpos"][index]
                mj.mj_forward(m, d)
                raw = panels(m, d, ctx, sc, opt, frame, 2 * np.pi * i / FPS / SECONDS)
                enc.stdin.write(overlay(raw, data["width"][index]).tobytes())
            enc.stdin.close()
        if enc.returncode:
            raise RuntimeError("gripper film encoding failed")
        tmp.replace(dst)
        from rendering.stills import record
        record('02_gripper_test',240,'outputs/traces/gripper_test.npz')
    finally:
        ctx.free()
        gl.free()


def main(preview=False):
    m = studio()
    data = test(m)
    d = mj.MjData(m)
    d.qpos[:] = data["qpos"][100]
    mj.mj_forward(m, d)
    product_views(m, d)
    movie(m, d, data, preview)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    main(parser.parse_args().preview)
