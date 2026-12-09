"""Capture two aligned Intel RealSense RGB-D frames into the demo's .npz format.

Install the optional dependency first:
    python -m pip install pyrealsense2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def save_frame(path: Path, color: np.ndarray, depth: np.ndarray, intr: object, scale: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        color=np.asarray(color, dtype=np.uint8)[:, :, :3],
        depth=np.asarray(depth, dtype=np.uint16),
        depth_scale=np.float64(scale),
        width=np.int32(intr.width),
        height=np.int32(intr.height),
        fx=np.float64(intr.fx),
        fy=np.float64(intr.fy),
        cx=np.float64(intr.ppx),
        cy=np.float64(intr.ppy),
    )


def capture(pipe: object, align: object) -> tuple[np.ndarray, np.ndarray, object, float]:
    import pyrealsense2 as rs

    frames = pipe.wait_for_frames(timeout_ms=5000)
    aligned = align.process(frames)
    color_frame = aligned.get_color_frame()
    depth_frame = aligned.get_depth_frame()
    if not color_frame or not depth_frame:
        raise RuntimeError("Did not receive both color and depth frames")
    # RealSense color frames are BGR; the demo's .npz convention is RGB.
    color = np.asanyarray(color_frame.get_data())[:, :, ::-1].copy()
    depth = np.asanyarray(depth_frame.get_data())
    return color, depth, color_frame.profile.as_video_stream_profile().intrinsics, pipe.get_active_profile().get_device().first_depth_sensor().get_depth_scale()


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture two RealSense RGB-D snapshots")
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--serial", default=None)
    parser.add_argument("--warmup", type=int, default=45)
    args = parser.parse_args()

    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise SystemExit(
            "pyrealsense2 is not installed. Use Python 3.11 if no wheel is available "
            "for your Python version, then run: python -m pip install pyrealsense2"
        ) from exc

    config = rs.config()
    if args.serial:
        config.enable_device(args.serial)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
    pipe = rs.pipeline()
    pipe.start(config)
    align = rs.align(rs.stream.color)
    try:
        for _ in range(args.warmup):
            pipe.wait_for_frames(timeout_ms=5000)
        print("Place the asymmetric target at roughly 0.5-1.5 m and keep still.")
        input("Press Enter to capture FRAME A...")
        first = capture(pipe, align)
        save_frame(args.output / "frame_a.npz", *first)
        print("Saved frame A.")
        input("Move the camera 5-15 cm and/or yaw slightly, keep 50%+ overlap, then press Enter...")
        second = capture(pipe, align)
        save_frame(args.output / "frame_b.npz", *second)
        print("Saved frame B.")
        print(f"Now run: python open3d_calibration_demo.py --mode npz --source {args.output / 'frame_a.npz'} --target {args.output / 'frame_b.npz'}")
    finally:
        pipe.stop()


if __name__ == "__main__":
    main()
