"""Two independent inspection views and exactly the corresponding onboard frames."""

from PIL import Image, ImageDraw
import numpy as np
from rendering.renderer import font
from rendering.camera import view
from rendering.player import Player
from scripts.safety import inside


def sheet(player):
    t = 7.72
    player.sample(t)
    player.m.vis.global_.fovy = 33
    front = view([1.067, 0, 1.062], [0.11, 0, 0.953])
    player.ren.update_scene(player.d, camera=front, scene_option=player.option)
    Image.fromarray(player.ren.render()).save(inside("outputs/images/18_symmetric_mounts.png"))
    im = Image.new("RGB", (1920, 1216), "#0e2024")
    draw = ImageDraw.Draw(im)
    ink = "#f3f6f2"
    mint = "#82e4ca"
    draw.text((48, 27), "R1    /    WRIST CAMERAS", font=font(29, True), fill=ink)
    draw.text(
        (1872, 46),
        f"SYNCHRONIZED VIEWS     /     {t:.2f} s",
        anchor="rm",
        font=font(22, True),
        fill=mint,
    )
    for i, (side, offset) in enumerate(
        (("left", [-0.86, 0.41, -0.68]), ("right", [0.86, 0.41, -0.68]))
    ):
        y = 130 + i * 564
        name = side + "_wrist_camera"
        player.sample(t)
        mod = player.d.cam(name)
        rot = mod.xmat.reshape(3, 3)
        anchor = player.d.body(side + "_Dex1_base_link")
        look = mod.xpos - anchor.xmat.reshape(3, 3)[:, 2] * 0.023
        player.m.vis.global_.fovy = 32
        cam = view(look + rot @ offset * 0.30, look)
        player.ren.update_scene(player.d, camera=cam, scene_option=player.option)
        for x, rgb in [(48, player.ren.render()), (976, player.frame(t, name))]:
            im.paste(Image.fromarray(rgb).resize((896, 504), Image.Resampling.LANCZOS), (x, y))
        fov = player.m.cam_fovy[player.m.camera(name).id]
        draw.text(
            (48, y - 34), side.upper() + " WRIST    /    MOUNT", font=font(20, True), fill=mint
        )
        draw.text((976, y - 34), "ONBOARD RGB", font=font(20, True), fill=mint)
        draw.text(
            (1872, y - 22), f"{fov:.0f}°  VERTICAL FOV", font=font(18, True), fill=ink, anchor="rm"
        )
    im.save(inside("outputs/images/16_wrist_modules.png"))
