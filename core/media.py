"""Helpers for making uploaded videos playable in modern browsers quickly."""
import subprocess
from pathlib import Path

import imageio_ffmpeg


def make_browser_mp4(source: str | Path, destination: str | Path, max_seconds: float = 0.0) -> None:
    """Prepare a browser-playable H.264 MP4, optionally trimmed to max_seconds for fast upload UX."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    trim_args = ["-t", str(max_seconds)] if max_seconds and max_seconds > 0 else []

    # Fast stream copy first when source is already H.264/AAC MP4 (takes < 0.3s)
    if source.suffix.lower() == ".mp4":
        probe = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(source)],
            capture_output=True,
            text=True,
        )
        info = (probe.stderr or "").lower()
        if "video: h264" in info:
            fast_cmd = [
                ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(source), *trim_args, "-map", "0:v:0", "-map", "0:a?",
                "-c", "copy", "-movflags", "+faststart", str(destination),
            ]
            fast_res = subprocess.run(fast_cmd, capture_output=True, text=True)
            if fast_res.returncode == 0 and destination.exists() and destination.stat().st_size > 0:
                return

    command = [
        ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), *trim_args, "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264",
        "-preset", "ultrafast", "-crf", "26", "-vf", "scale='min(960,iw)':-2",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "128k",
        str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        destination.unlink(missing_ok=True)
        detail = (result.stderr or "FFmpeg could not decode this video.").strip()[-1200:]
        raise RuntimeError(f"Could not prepare browser-playable video: {detail}")
