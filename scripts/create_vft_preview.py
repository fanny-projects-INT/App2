"""Create a lightweight browser preview beside a VFT MP4, keeping its timeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import imageio_ffmpeg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    source = args.source
    if not source.is_file() or source.suffix.lower() != ".mp4":
        parser.error("source must be an existing MP4")
    target = source.with_name(source.stem + ".preview.mp4")
    temporary = source.with_name(source.stem + ".preview.converting.mp4")
    if target.exists():
        print(f"Already exists: {target}")
        return
    if temporary.exists():
        parser.error(f"Incomplete preview exists: {temporary}")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-stats", "-i", str(source),
        "-map", "0:v:0", "-an", "-vf", "fps=20,scale=480:-2", "-c:v", "libx264",
        "-preset", "ultrafast", "-crf", "30", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", "-y", str(temporary),
    ]
    try:
        subprocess.run(command, check=True)
        if temporary.stat().st_size == 0:
            raise RuntimeError("Empty preview")
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Ready: {target} ({target.stat().st_size / 1024**2:.0f} MiB)")


if __name__ == "__main__":
    main()
