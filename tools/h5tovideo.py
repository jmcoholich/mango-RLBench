import argparse
from pathlib import Path
import shutil
import subprocess

import cv2
import h5py


def create_video_from_h5(path, output_filename, fps=30):
    with h5py.File(path, "r") as file:
        frames = file["rgb_frames"][:]

    # Read the first frame to get the dimensions
    height, width, layers = frames[0, 0].shape
    size = (width, height)

    # Initialize the video writer (WebM/VP8). Fall back to ffmpeg if unavailable.
    out = cv2.VideoWriter(output_filename, cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    if out.isOpened():
        for frame in frames:
            out.write(frame[0])
        out.release()
        print(f"Video '{output_filename}' created successfully.")
        return

    out.release()
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "OpenCV cannot write VP8 WebM and ffmpeg is not installed. "
            "Install ffmpeg with libvpx support or use a different codec/container."
        )

    width, height = size
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libvpx-vp9",
        "-b:v",
        "0",
        "-crf",
        "30",
        output_filename,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for frame in frames:
            proc.stdin.write(frame[0].tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError("ffmpeg failed to write the WebM file.")
    print(f"Video '{output_filename}' created successfully (via ffmpeg).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert H5 video to WebM.")
    parser.add_argument("h5_path", help="Path to the input .h5 file.")
    parser.add_argument("--fps", type=int, default=10, help="Output video FPS.")
    args = parser.parse_args()

    input_path = Path(args.h5_path)
    output_video = str(input_path.with_suffix(".webm"))
    create_video_from_h5(str(input_path), output_video, args.fps)
