"""
tracker_tester.py
=================
Debug runner & visualizer for Stage 0..5 edge detection + EdgeTracker on video.

Usage examples
--------------
    # Run on test_data/1.mp4 with live debug window and save debug video:
    python tracker_tester.py

    # Headless run (saves debug/tracker_debug.mp4 without opening a window):
    python tracker_tester.py --no-show

    # Custom video, reverse direction, or max frames:
    python tracker_tester.py --video test_data/1.mp4 --reverse --max-frames 150

Controls (when live window is open)
-----------------------------------
    SPACE : pause / resume
    n     : step one frame (while paused)
    q/ESC : quit
"""
import argparse
import os
import time
import cv2
import numpy as np

from core.edge_tracker import ContainerStitcher, EdgeTracker, estimate_step_displacement
from stages import CLASS_COLORS_BGR


def render_tracker_debug(s5, tracker, confirmed_edges, frame_idx, dt_ms, stitcher=None):
    """Render an annotated debug frame showing Stage 5 segments/edges and EdgeTracker state."""
    base = s5["bgr"].copy()
    h, w = base.shape[:2]

    # Subtle Stage 5 class tint at the bottom strip (height 18 px) for context
    lbl = s5["decoded_labels"]
    tint_bar = np.zeros((16, w, 3), dtype=np.uint8)
    for cid, col in CLASS_COLORS_BGR.items():
        tint_bar[:, lbl == cid] = col

    # 1. Draw entry zone boundary
    entry_x = int(
        round(
            (1.0 - tracker.new_edge_ratio) * w
            if tracker.reverse_direction
            else tracker.new_edge_ratio * w
        )
    )
    cv2.line(base, (entry_x, 0), (entry_x, h - 1), (255, 180, 0), 1, cv2.LINE_AA)

    # 2. Draw filtered Stage 5 detections (excluding black padding) as cyan ticks
    active_edges, _ = tracker._extract_stage_inputs(s5, None)
    for det in active_edges:
        xd = int(round(det["x_subpx"]))
        cv2.line(base, (xd, 0), (xd, 12), (255, 255, 0), 2)
        cv2.line(base, (xd, h - 13), (xd, h - 1), (255, 255, 0), 2)

    # 3. Draw all active tracks (tentative, lost, confirmed)
    confirmed_by_id = {e["id"]: e for e in confirmed_edges}
    n_tentative = 0
    n_lost = 0

    for tr in tracker.tracks:
        xt = int(round(tr["current_x"]))
        state = tr["state"]

        if state == "confirmed":
            info = confirmed_by_id.get(tr["id"], tr)
            valid = info["velocity_valid"] and tr["movement_valid"]
            col = (0, 220, 0) if valid else (0, 80, 255)
            thick = 2
            cv2.line(base, (xt, 0), (xt, h - 1), col, thick, cv2.LINE_AA)

            # Label: ID, transition, velocity
            cl = tr.get("class_left") or "?"
            cr = tr.get("class_right") or "?"
            y_off = 30 + (tr["id"] % 5) * 18
            label = f"#{tr['id']} {cl}->{cr} v={tr['velocity']:+.1f}"
            cv2.putText(
                base, label, (max(2, xt - 25), y_off),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA
            )
            cv2.putText(
                base, label, (max(2, xt - 25), y_off),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA
            )
        elif state == "tentative":
            n_tentative += 1
            cv2.line(base, (xt, 16), (xt, h - 17), (0, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(
                base, f"?{tr['id']}", (max(2, xt - 8), h - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 255), 1, cv2.LINE_AA
            )
        elif state == "lost":
            n_lost += 1
            # Draw predicted x for lost tracks as dashed-style gray markers
            xp = int(round(tr["predicted_x"]))
            for y in range(20, h - 20, 14):
                cv2.line(base, (xp, y), (xp, min(y + 6, h - 20)), (160, 160, 160), 1)

    # 4. Header HUD (3 compact lines so text fits even on narrow frames)
    hud_w = max(w, 560)
    hdr = np.full((62, hud_w, 3), 24, dtype=np.uint8)
    vel_str = f"{tracker.container_velocity:+.2f}" if tracker.has_container_velocity else "n/a"
    fps = 1000.0 / dt_ms if dt_ms > 0 else 0.0
    line1 = (
        f"Frame {frame_idx:04d} | S5 edges={len(active_edges)}/{len(s5['decoded_edges'])} "
        f"conf={s5['decode_confidence']:.2f} | V_cont={vel_str} px/f"
    )
    stitch_str = ""
    if stitcher is not None and stitcher.roi_w:
        stitch_str = f" | disp={abs(stitcher.disp_since_last):.1f}/{stitcher.roi_w}px tiles={len(stitcher.tiles)}"
    line2 = (
        f"Tracks: ok={len(confirmed_edges)} tent={n_tentative} lost={n_lost} | "
        f"{dt_ms:.1f} ms ({fps:.1f} FPS){stitch_str}"
    )
    line3 = (
        "GREEN=ok  RED=anomaly  YELLOW=tentative  GRAY=lost  CYAN=S5  BLUE=entry"
    )
    cv2.putText(hdr, line1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(hdr, line2, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 240, 200), 1, cv2.LINE_AA)
    cv2.putText(hdr, line3, (8, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (170, 210, 250), 1, cv2.LINE_AA)

    if hud_w > w:
        pad_r = hud_w - w
        base = cv2.copyMakeBorder(base, 0, 0, 0, pad_r, cv2.BORDER_CONSTANT, value=(15, 15, 15))
        tint_bar = cv2.copyMakeBorder(tint_bar, 0, 0, 0, pad_r, cv2.BORDER_CONSTANT, value=(15, 15, 15))

    return np.vstack([hdr, base, tint_bar])


def main():
    ap = argparse.ArgumentParser(description="Debug visualizer for Stage 0..5 + EdgeTracker")
    ap.add_argument("--video", default="test_data/1.mp4", help="Input video path")
    ap.add_argument("--out", default="debug/tracker_debug.mp4", help="Output debug video path (empty to skip)")
    ap.add_argument("--no-show", action="store_true", help="Run headless without cv2.imshow window")
    ap.add_argument("--max-frames", type=int, default=0, help="Max frames to process (0 = all)")
    ap.add_argument("--stride", type=int, default=1, help="Process every Nth frame")
    ap.add_argument("--reverse", action="store_true", help="Set reverse_direction=True on EdgeTracker")
    ap.add_argument("--entry-ratio", type=float, default=1.0, help="new_edge_ratio for EdgeTracker (default: 1.0 for debugging)")
    ap.add_argument("--conf", type=float, default=0.0, help="min_decode_confidence for EdgeTracker")
    ap.add_argument("--slow", type=float, default=5.0, help="Slowdown factor for saved debug video (default: 5.0 -> 6 FPS)")
    ap.add_argument("--delay", type=int, default=150, help="Delay in ms between frames in live window (default: 150)")
    ap.add_argument("--save-sample", default="", help="Optional path to save a sample debug PNG (e.g. debug/tracker_sample.png)")
    ap.add_argument("--stitch-dir", default="debug/stitch", help="Directory to save ROI tiles and stitched full_container.png (empty to disable)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {args.video}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {args.video} | {total_frames} frames @ {src_fps:.2f} FPS")

    tracker = EdgeTracker(
        reverse_direction=args.reverse,
        new_edge_ratio=args.entry_ratio,
        min_decode_confidence=args.conf,
    )
    stitcher = ContainerStitcher(args.stitch_dir) if args.stitch_dir else None

    writer = None
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    paused = False
    frame_idx = 0
    processed = 0
    times_ms = []
    true_edge_ids = set()
    sample_saved = False

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break

                if frame_idx % max(1, args.stride) != 0:
                    frame_idx += 1
                    continue

                t0 = time.perf_counter()
                confirmed, s5 = tracker.update_from_frame(frame)
                if stitcher is not None:
                    stitcher.update(s5, estimate_step_displacement(tracker))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                times_ms.append(dt_ms)
                true_edge_ids.update(
                    tr["id"] for tr in tracker.tracks
                    if tr["state"] == "confirmed"
                    and tr["movement_valid"]
                    and tr["velocity_valid"]
                )

                vis = render_tracker_debug(s5, tracker, confirmed, frame_idx, dt_ms, stitcher=stitcher)

                if args.out:
                    if writer is None:
                        vh, vw = vis.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        out_fps = max(1.0, (src_fps / max(1, args.stride)) / max(0.1, args.slow))
                        writer = cv2.VideoWriter(args.out, fourcc, out_fps, (vw, vh))
                    writer.write(vis)

                if args.save_sample and not sample_saved and len(confirmed) > 0:
                    os.makedirs(os.path.dirname(args.save_sample) or ".", exist_ok=True)
                    cv2.imwrite(args.save_sample, vis)
                    sample_saved = True

                processed += 1
                if processed % 30 == 0 or processed == 1:
                    vel = f"{tracker.container_velocity:+.2f}" if tracker.has_container_velocity else "n/a"
                    print(
                        f"Frame {frame_idx:4d}: s5_edges={len(s5['decoded_edges']):2d} "
                        f"conf={s5['decode_confidence']:.2f} "
                        f"tracks={len(tracker.tracks):2d} confirmed={len(confirmed):2d} "
                        f"v_cont={vel} ({dt_ms:.1f} ms)"
                    )

                frame_idx += 1
                if args.max_frames and processed >= args.max_frames:
                    break

            if not args.no_show:
                cv2.imshow("EdgeTracker Debug (SPACE=pause, n=step, q=quit)", vis)
                key = cv2.waitKey(max(1, args.delay) if not paused else 30) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    paused = not paused
                elif key == ord("n") and paused:
                    # Step one frame while staying paused
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t0 = time.perf_counter()
                    confirmed, s5 = tracker.update_from_frame(frame)
                    if stitcher is not None:
                        stitcher.update(s5, estimate_step_displacement(tracker))
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    times_ms.append(dt_ms)
                    true_edge_ids.update(
                        tr["id"] for tr in tracker.tracks
                        if tr["state"] == "confirmed"
                        and tr["movement_valid"]
                        and tr["velocity_valid"]
                    )
                    vis = render_tracker_debug(s5, tracker, confirmed, frame_idx, dt_ms, stitcher=stitcher)
                    if writer is not None:
                        writer.write(vis)
                    frame_idx += 1
                    processed += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    if stitcher is not None:
        pano = stitcher.finalize()
        if pano is not None:
            print(
                f"Stitched {len(stitcher.tiles)} ROI tiles (roi_w={stitcher.roi_w}px, "
                f"total_disp={stitcher.total_disp:+.1f}px) -> "
                f"{os.path.join(args.stitch_dir, 'full_container.png')} ({pano.shape[1]}x{pano.shape[0]}px)"
            )

    if times_ms:
        mean_ms = float(np.mean(times_ms))
        print(
            f"\nDone: processed {processed} frames | "
            f"mean={mean_ms:.1f} ms/frame ({1000.0 / mean_ms:.1f} FPS)"
        )
        if args.out:
            print(f"Saved debug video -> {args.out}")
        if args.save_sample and sample_saved:
            print(f"Saved sample frame -> {args.save_sample}")
    print(f"True edges: {len(true_edge_ids)}")


if __name__ == "__main__":
    main()
