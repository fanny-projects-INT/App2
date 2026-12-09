"""Create browser-compatible MP4 files beside VFT camera recordings.

Usage:
    python scripts/convert_vft_videos.py "\\\\server\\share\\...\\CompressedCam_mouse_session.avi"
    python scripts/convert_vft_videos.py "\\\\server\\share\\VFT_data" --all
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys

import imageio_ffmpeg


def convert(source: Path, overwrite: bool = False) -> bool:
    target = source.with_suffix(".mp4")
    temporary = source.with_suffix(".converting.mp4")
    if target.exists() and not overwrite:
        print(f"Already exists: {target}")
        return False
    if temporary.exists():
        raise RuntimeError(f"Incomplete conversion exists: {temporary}")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(source)], capture_output=True, text=True)
    video_match = re.search(r"Video:\s*([\w]+)", probe.stderr)
    if not video_match:
        raise RuntimeError("No video stream found")
    video_codec = video_match.group(1).casefold()
    video_options = ["-c:v", "copy"] if video_codec == "h264" else [
        "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p",
    ]
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(source),
        "-map", "0:v:0", "-map", "0:a?", *video_options, "-c:a", "aac",
        "-movflags", "+faststart", "-y", str(temporary),
    ]
    print(f"Converting: {source}", flush=True)
    try:
        subprocess.run(command, check=True)
        if temporary.stat().st_size == 0:
            raise RuntimeError("FFmpeg produced an empty file")
        temporary.replace(target)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Ready: {target} ({target.stat().st_size / 1024**3:.2f} GiB)", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="An AVI file or the VFT_data root directory")
    parser.add_argument("--all", action="store_true", help="Convert every CompressedCam AVI under the directory")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing MP4")
    args = parser.parse_args()
    if args.all:
        if not args.path.is_dir():
            parser.error("--all requires a directory")
        sources = sorted(args.path.rglob("CompressedCam_*.avi"))
    elif args.path.is_file() and args.path.suffix.casefold() == ".avi":
        sources = [args.path]
    else:
        parser.error("Provide one AVI file or a directory with --all")
    errors = 0
    for source in sources:
        try:
            convert(source, args.overwrite)
        except (OSError, subprocess.CalledProcessError, RuntimeError) as error:
            print(f"ERROR {source}: {error}", file=sys.stderr)
            errors += 1
    print(f"Finished: {len(sources)} AVI files, {errors} errors")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
