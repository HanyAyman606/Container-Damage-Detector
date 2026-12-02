#!/usr/bin/env python3
"""
main.py
=======
Runs Stages 0..5 + EdgeTracker on every frame of a container video and
stitches ROI-width-displaced tiles into a single full container image.

Usage:
    python main.py test_data/1.mp4 --out output/full_container.png
"""
import argparse
import os
import time
import cv2 as cv
import numpy as np

from core.edge_tracker import ContainerStitcher, EdgeTracker, estimate_step_displacement


def stitch_video(
    video_path,
    out_path="output/full_container.png",
    tiles_dir="",
    stride=1,
    max_frames=0,
    reverse=False,
    entry_ratio=1.0,
    min_conf=0.0,
):
    """Process video frames through S0..S5 + EdgeTracker and save the full stitched container."""
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    tracker = EdgeTracker(
        reverse_direction=reverse,
        new_edge_ratio=entry_ratio,
        min_decode_confidence=min_conf,
    )
    stitcher = ContainerStitcher(out_dir=tiles_dir, save_tiles=bool(tiles_dir))

    frame_idx = 0
    processed = 0
    times_ms = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % max(1, stride) != 0:
                frame_idx += 1
                continue

            t0 = time.perf_counter()
            _, s5 = tracker.update_from_frame(frame)
            stitcher.update(s5, estimate_step_displacement(tracker))
            times_ms.append((time.perf_counter() - t0) * 1000.0)

            processed += 1
            frame_idx += 1
            if max_frames and processed >= max_frames:
                break
    finally:
        cap.release()

    panorama = stitcher.finalize(out_path=out_path)
    return panorama, stitcher, times_ms, processed


def main():
    ap = argparse.ArgumentParser(description="Stitch full container image using Stages 0..5 + EdgeTracker")
    ap.add_argument("video", nargs="?", default="test_data/1.mp4", help="Input video path")
    ap.add_argument("--out", default="output/full_container.png", help="Output full container image path")
    ap.add_argument("--tiles-dir", default="", help="Optional directory to also save individual ROI tiles")
    ap.add_argument("--stride", type=int, default=1, help="Process every Nth frame")
    ap.add_argument("--max-frames", type=int, default=0, help="Max frames to process (0 = all)")
    ap.add_argument("--reverse", action="store_true", help="Set reverse_direction=True on EdgeTracker")
    ap.add_argument("--entry-ratio", type=float, default=1.0, help="new_edge_ratio for EdgeTracker")
    ap.add_argument("--conf", type=float, default=0.0, help="min_decode_confidence for EdgeTracker")
    args = ap.parse_args()

    panorama, stitcher, times_ms, processed = stitch_video(
        video_path=args.video,
        out_path=args.out,
        tiles_dir=args.tiles_dir,
        stride=args.stride,
        max_frames=args.max_frames,
        reverse=args.reverse,
        entry_ratio=args.entry_ratio,
        min_conf=args.conf,
    )

    if times_ms:
        mean_ms = float(np.mean(times_ms))
        print(f"Processed {processed} frames | mean={mean_ms:.1f} ms/frame ({1000.0 / mean_ms:.1f} FPS)")
    if panorama is not None:
        print(
            f"Saved full container ({panorama.shape[1]}x{panorama.shape[0]}px, "
            f"{len(stitcher.tiles)} tiles, roi_w={stitcher.roi_w}px, "
            f"total_disp={stitcher.total_disp:+.1f}px) -> {os.path.normpath(args.out)}"
        )


if __name__ == "__main__":
    main()
