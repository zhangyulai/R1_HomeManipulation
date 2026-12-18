"""Record the source of the two independent tests and make the task preview sheets."""

import hashlib, json, subprocess
from scripts.safety import inside, guard


def record(stem, frames, trace=None):
    def digest(f):
        return hashlib.sha256(inside(f).read_bytes()).hexdigest()

    movie = inside(f"outputs/videos/{stem}.mp4")
    data = dict(
        file=movie.name,
        frames=frames,
        fps=30,
        trace=trace,
        source_sha256=digest(trace) if trace else None,
        robot_sha256=digest("assets/robots/r1/r1.xml") if trace else None,
        sha256=digest(movie),
    )
    inside(f"outputs/reports/{stem}.json").write_text(json.dumps(data, indent=2))


def shots():
    from PIL import Image
    from rendering.player import Player

    from rendering.mounts import sheet as mount_sheet

    with Player() as p:
        mount_sheet(p)
        for stem, t, cam in [
            ("06_robot_in_house", 11.99, "third_person_camera"),
            ("10_grasp_detail", 11.99, "grasp_camera"),
            ("12_transport", 36.5, "film"),
            ("13_finish", 53.6, "film"),
        ]:
            Image.fromarray(p.frame(t, cam)).save(inside("outputs/images/" + stem + ".png"))


def sheet():
    # Direct crop from the actual encoded film, including the original jaw contours.
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            "12.34",
            "-i",
            str(inside("outputs/videos/10_final_demo.mp4")),
            "-vf",
            "crop=1120:736:324:268",
            "-frames:v",
            "1",
            "-y",
            str(inside("outputs/images/14_gripper_contact.png")),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-ss",
            "11.9",
            "-i",
            str(inside("outputs/videos/10_final_demo.mp4")),
            "-frames:v",
            "1",
            "-y",
            str(inside("outputs/images/17_final_demo.png")),
        ],
        check=True,
    )
    frames = [32, 256, 355, 410, 635, 828, 1038, 1189, 1320, 1424, 1479, 1640]
    select = "+".join("eq(n,%d)" % x for x in frames)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "2",
            "-i",
            str(inside("outputs/videos/10_final_demo.mp4")),
            "-vf",
            f"select='{select}',scale=480:270,tile=3x4",
            "-frames:v",
            "1",
            "-q:v",
            "2",
            "-y",
            str(inside("outputs/images/storyboard.jpg")),
        ],
        check=True,
    )


if __name__ == "__main__":
    guard()
    shots()
    sheet()
