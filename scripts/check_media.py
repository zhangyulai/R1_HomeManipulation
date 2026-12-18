"""Shared digests, JSON reader and frame-by-frame MP4 validation."""

from fractions import Fraction
import hashlib
import json
import struct
import subprocess

from scripts.safety import inside

FPS = 30


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    sha = hashlib.sha256()
    with inside(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def read_json(path):
    return json.loads(inside(path).read_text(encoding="utf-8"))


def probe(path):
    # ffprobe 4.4 calls the presentation timestamp pkt_pts. Newer builds use pts.
    entries = (
        "format=format_name,nb_streams:"
        "stream=codec_name,width,height,pix_fmt,avg_frame_rate,r_frame_rate,"
        "nb_frames,start_pts,duration_ts,time_base:"
        "frame=pts,pkt_pts,best_effort_timestamp,duration,pkt_duration,width,height,pix_fmt"
    )
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-threads",
        "1",
        "-protocol_whitelist",
        "file",
        "-select_streams",
        "v:0",
        "-show_entries",
        entries,
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=300, stdin=subprocess.DEVNULL)
    require(
        result.returncode == 0 and not result.stderr.strip(),
        result.stderr.decode(errors="replace")[:600] or "ffprobe failed",
    )
    doc = json.loads(result.stdout)
    fmt = doc["format"]
    require(
        "mp4" in fmt["format_name"].split(",") and fmt["nb_streams"] == 1,
        "Expected a single video stream in MP4",
    )
    (stream,) = doc["streams"]
    require(stream["codec_name"] == "h264", "Expected H.264")
    require(
        Fraction(stream["avg_frame_rate"]) == Fraction(stream["r_frame_rate"]) == FPS,
        "Expected 30 frames per second",
    )
    fields = {"width": 1920, "height": 1080, "pix_fmt": "yuv420p"}
    require(all(stream[k] == v for k, v in fields.items()), "Unexpected stream format")
    frames = doc["frames"]
    count = len(frames)
    require(count == int(stream["nb_frames"]) and count > 1, "Decoded frame count mismatch")
    step = 1 / (FPS * Fraction(stream["time_base"]))
    require(step > 0 and step.denominator == 1, "Non-integral frame interval")
    step = int(step)
    require(
        stream["start_pts"] == 0 and stream["duration_ts"] == count * step,
        "Unexpected starting timestamp or duration",
    )
    pts_sha = hashlib.sha256()
    for i, frame in enumerate(frames):
        pts = frame.get("pts", frame.get("pkt_pts"))
        duration = frame.get("duration", frame.get("pkt_duration"))
        require(
            pts == frame["best_effort_timestamp"] == i * step,
            f"Frame {i} expected PTS {i * step}, found {pts}",
        )
        require(duration == step, f"Frame {i} unexpected duration {duration}")
        require(all(frame[k] == v for k, v in fields.items()), f"Frame {i} format changed")
        pts_sha.update(struct.pack("<q", pts))
    return dict(
        **fields,
        codec=stream["codec_name"],
        fps=FPS,
        frames=count,
        seconds=count / FPS,
        time_base=stream["time_base"],
        first_pts=0,
        pts_step=step,
        last_pts=pts,
        pts_sha256_le_i64=pts_sha.hexdigest(),
        continuous=True,
    )
