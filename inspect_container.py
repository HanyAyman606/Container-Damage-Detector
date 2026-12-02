#!/usr/bin/env python3
"""
inspect_container.py
====================
Runs Stages 6..9 (self-calibration, residual, damage channels, fusion report)
on a stitched full container image produced by main.py.

Usage:
    python inspect_container.py output/full_container.png --out output/inspection
"""
import argparse
import json
import os
import time
import cv2

from core.edge_tracker import run_stages_until_5
from stages import (
    s6_self_calibrate,
    s7_residual,
    s8_damage_channels,
    s9_fusion_report,
)


def inspect_full_image(image_path, out_dir="output/inspection", mm_per_px=None, max_work_dim=640):
    """Run S0..S5 to obtain geometry/lighting state, then run S6..S9 damage inspection."""
    os.makedirs(out_dir, exist_ok=True)
    timings_ms = {}

    t0 = time.perf_counter()
    state = run_stages_until_5(image_path, mm_per_px=mm_per_px, max_work_dim=max_work_dim)
    timings_ms["s0_to_s5"] = round((time.perf_counter() - t0) * 1000.0, 2)

    rest_stages = [
        (6, "s6_self_calibrate", s6_self_calibrate.run, s6_self_calibrate.render_debug),
        (7, "s7_residual", s7_residual.run, s7_residual.render_debug),
        (8, "s8_damage_channels", s8_damage_channels.run, s8_damage_channels.render_debug),
        (9, "s9_fusion_report", s9_fusion_report.run, s9_fusion_report.render_debug),
    ]

    for _, st_name, run_fn, dbg_fn in rest_stages:
        t1 = time.perf_counter()
        state = run_fn(state)
        timings_ms[st_name] = round((time.perf_counter() - t1) * 1000.0, 2)
        cv2.imwrite(os.path.join(out_dir, f"{st_name}.png"), dbg_fn(state))

    report = {
        "image": image_path,
        "width_px": state["width"],
        "height_px": state["height"],
        "wall_mode": state.get("wall_mode", "CORRUGATED"),
        "learned_widths_mm": state.get("learned_widths_mm"),
        "estimated_light_alpha_deg": state.get("estimated_light_alpha_deg"),
        "decode_confidence": state.get("decode_confidence"),
        "damage_report": state.get("damage_report"),
        "timings_ms": timings_ms,
    }
    with open(os.path.join(out_dir, "damage_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return state, report


def main():
    ap = argparse.ArgumentParser(description="Run Stages 6..9 damage inspection on full container image")
    ap.add_argument("image", nargs="?", default="output/full_container.png", help="Full container image path")
    ap.add_argument("--out", default="output/inspection", help="Output directory for S6..S9 debug PNGs & JSON")
    ap.add_argument("--mm-per-px", type=float, default=None, help="Optional nominal mm/px override")
    ap.add_argument("--max-work-dim", type=int, default=640, help="Working pyramid max dim (0 = full resolution)")
    args = ap.parse_args()

    max_dim = args.max_work_dim if args.max_work_dim > 0 else None
    state, report = inspect_full_image(
        args.image,
        out_dir=args.out,
        mm_per_px=args.mm_per_px,
        max_work_dim=max_dim,
    )

    rep = report["damage_report"]
    print(f"Inspected {args.image} -> {os.path.normpath(args.out)}")
    print("Stage timings (ms):", report["timings_ms"])
    print(
        f"Mode={report['wall_mode']}, learned_widths={report['learned_widths_mm']} mm, "
        f"alpha={report['estimated_light_alpha_deg']}d, conf={report['decode_confidence']:.2f}"
    )
    print(
        f"Structural Damage: {rep['structural_damage_min_pct']:.2f}% .. {rep['structural_damage_max_pct']:.2f}% "
        f"({rep['confirmed_damage_mm2']} mm2)"
    )
    print(
        f"Surface Scratches: {rep['surface_scratch_pct']:.2f}% ({rep['surface_scratch_mm2']} mm2) | "
        f"Rust(excl)={rep['rust_excluded_pct']}% | Markings={rep['marking_sticker_pct']}%"
    )
    print(f"Defects count: {len(rep['defects'])}")


if __name__ == "__main__":
    main()
