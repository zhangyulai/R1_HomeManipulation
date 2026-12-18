"""Use threaded video decoding for long recordings, preserving all frame checks."""

from unittest.mock import patch
import subprocess
from scripts import check_media
from scripts.safety import guard


class Decoder:
    DEVNULL = subprocess.DEVNULL

    @staticmethod
    def run(cmd, **kwargs):
        args = list(cmd)
        check_media.require(
            args[0] == "ffprobe" and "-threads" in args, "unexpected decoder"
        )
        args[args.index("-threads") + 1] = "6"
        kwargs["timeout"] = 1200
        return subprocess.run(args, **kwargs)


def probe(path):
    # Only the media checker's child process can see the decoder configuration.
    with patch.object(check_media, "subprocess", Decoder):
        return check_media.probe(path)


def record():
    from rendering import whole_table
    from . import marathon

    with patch.object(whole_table, "probe", probe):
        return marathon.record()


if __name__ == "__main__":
    guard()
    record()
