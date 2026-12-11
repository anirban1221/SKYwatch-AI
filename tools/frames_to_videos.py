"""Rebuild playable, sampled MP4s from the AU-AIR frame-image archive.

These are reconstructed clips made from the distributed JPEG frames, not the
original raw camera recordings. The file names identify recording and source
frame number, for example frame_20190829091111_x_0003112.jpg.
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import cv2


NAME = re.compile(
    r"^frame_(?P<recording>\d{14})_(?P<stream>x+)_(?P<index>\d+)\.(?:jpg|jpeg|png)$",
    re.IGNORECASE,
)


def collect_sequences(frames_dir):
    sequences = defaultdict(list)
    for path in Path(frames_dir).rglob("*"):
        if not path.is_file():
            continue
        match = NAME.match(path.name)
        if match:
            # The recording timestamp identifies one of the 8 source streams;
            # the x/xx token varies within some streams, so keep it in the same clip.
            key = match["recording"]
            sequences[key].append((int(match["index"]), path))
    return {key: sorted(items) for key, items in sequences.items()}


def write_video(name, frames, output_dir, fps):
    first = cv2.imread(str(frames[0][1]))
    if first is None:
        raise RuntimeError(f"Could not read image: {frames[0][1]}")
    height, width = first.shape[:2]
    output = Path(output_dir) / f"{name}.mp4"
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create MP4: {output}")
    written = 0
    try:
        for _, image_path in frames:
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Skipping unreadable frame: {image_path}")
                continue
            if image.shape[1] != width or image.shape[0] != height:
                image = cv2.resize(image, (width, height))
            writer.write(image)
            written += 1
    finally:
        writer.release()
    return output, written


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames_dir", help="Folder containing extracted AU-AIR JPG frames")
    parser.add_argument("--output-dir", default="samples/auair", help="Where to write MP4s")
    parser.add_argument("--fps", type=float, default=5.0,
                        help="Playback rate for the sampled frames (default: 5 fps)")
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be greater than zero")
    sequences = collect_sequences(args.frames_dir)
    if not sequences:
        raise SystemExit(
            "No AU-AIR frame names found. Expected names like "
            "frame_20190829091111_x_0003112.jpg. Check the extracted frames folder."
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(sequences)} frame sequences.")
    for name, frames in sorted(sequences.items()):
        output, written = write_video(name, frames, output_dir, args.fps)
        print(f"Wrote {output} ({written} frames at {args.fps:g} fps)")
    print("These MP4s are reconstructed sampled-frame clips, not original raw videos.")


if __name__ == "__main__":
    main()
