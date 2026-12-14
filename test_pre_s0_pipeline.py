#!/usr/bin/env python3
"""
test_pre_s0_pipeline.py
=======================
Tester that runs the Pre-S0 apparent container cropper (`core.container_cropper`)
to isolate the container and ignore the cab, then runs the full S0..S9 pipeline
on just the cropped container.

Usage:
    python test_pre_s0_pipeline.py C:\\Users\\Yassin\\Downloads\\sedr.jpg
    python test_pre_s0_pipeline.py test_data\\container2.jpg --out out\\test_pre_s0_c2
"""
import argparse
import json
import os
import time
import cv2

from core.container_cropper import crop_apparent_container, render_debug as render_crop_debug
from stages import (
    s0_load,
    s1_preprocess,
    s2_gradient,
    s3_profile,
    s4_edge_candidates,
    s5_decode,
    s6_self_calibrate,
    s7_residual,
    s8_damage_channels,
    s9_fusion_report,
)


STAGES = [
    (0, "s0_load",            s0_load.run,            s0_load.render_debug),
    (1, "s1_preprocess",      s1_preprocess.run,      s1_preprocess.render_debug),
    (2, "s2_gradient",        s2_gradient.run,        s2_gradient.render_debug),
    (3, "s3_profile",         s3_profile.run,         s3_profile.render_debug),
    (4, "s4_edge_candidates", s4_edge_candidates.run, s4_edge_candidates.render_debug),
    (5, "s5_decode",          s5_decode.run,          s5_decode.render_debug),
    (6, "s6_self_calibrate",  s6_self_calibrate.run,  s6_self_calibrate.render_debug),
    (7, "s7_residual",        s7_residual.run,        s7_residual.render_debug),
    (8, "s8_damage_channels", s8_damage_channels.run, s8_damage_channels.render_debug),
    (9, "s9_fusion_report",   s9_fusion_report.run,   s9_fusion_report.render_debug),
]


def run_pre_s0_and_stages(image_path, out_dir=None, mm_per_px=None, until_stage=9):
    orig_bgr = cv2.imread(image_path)
    if orig_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    stem = os.path.splitext(os.path.basename(image_path))[0]
    if out_dir is None:
        out_dir = os.path.join("out", f"pre_s0_{stem}")
    os.makedirs(out_dir, exist_ok=True)

    timings_ms = {}

    # Pre-S0: crop apparent container and ignore cab
    t0 = time.perf_counter()
    crop_res = crop_apparent_container(orig_bgr)
    timings_ms["pre_s0_crop"] = round((time.perf_counter() - t0) * 1000.0, 2)

    cv2.imwrite(os.path.join(out_dir, "pre_s0_cropped.png"), crop_res["cropped_bgr"])
    cv2.imwrite(os.path.join(out_dir, "pre_s0_crop_debug.png"), render_crop_debug(orig_bgr, crop_res))

    # Run S0..S9 on just the cropped container
    state = None
    for st_num, st_name, run_fn, dbg_fn in STAGES:
        if st_num > until_stage:
            break
        ts = time.perf_counter()
        if st_num == 0:
            state = run_fn(bgr=crop_res["cropped_bgr"], mm_per_px=mm_per_px, name=f"{stem}_cropped")
        else:
            state = run_fn(state)
        timings_ms[st_name] = round((time.perf_counter() - ts) * 1000.0, 2)

        vis = dbg_fn(state, gt_labels=None) if st_num in (5, 6) else dbg_fn(state)
        cv2.imwrite(os.path.join(out_dir, f"{st_name}.png"), vis)

    state["timings_ms"] = timings_ms
    state["pre_s0_bbox"] = list(crop_res["bbox"])

    if until_stage >= 5:
        summary = {
            "image": image_path,
            "original_shape_hw": list(crop_res["original_shape"]),
            "pre_s0_bbox_xyxy": list(crop_res["bbox"]),
            "crop_shape_hw": list(crop_res["crop_shape"]),
            "width_px": state["width"],
            "height_px": state["height"],
            "wall_mode": state.get("wall_mode", "CORRUGATED"),
            "decoded_scale_mm_px": state["decoded_scale_mm_px"],
            "decoded_phase_mm": state["decoded_phase_mm"],
            "estimated_light_alpha_deg": state["estimated_light_alpha_deg"],
            "decode_confidence": state["decode_confidence"],
            "learned_widths_mm": state.get("learned_widths_mm"),
            "damage_report": state.get("damage_report"),
            "timings_ms": timings_ms,
        }
        with open(os.path.join(out_dir, "pipeline_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return crop_res, state, out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?", default=r"C:\Users\Yassin\Downloads\sedr.jpg", help="Input image path")
    ap.add_argument("--out", default=None, help="Output directory")
    ap.add_argument("--mm-per-px", type=float, default=None, help="Optional nominal mm/px override")
    ap.add_argument("--until", type=int, default=9, choices=list(range(10)), help="Run stages 0..N (default: 9)")
    args = ap.parse_args()

    crop_res, st, out_dir = run_pre_s0_and_stages(
        args.input,
        out_dir=args.out,
        mm_per_px=args.mm_per_px,
        until_stage=args.until,
    )

    print(f"Pre-S0 bbox (x0,y0,x1,y1): {crop_res['bbox']} | crop shape (H,W): {crop_res['crop_shape']}")
    print(f"Saved Pre-S0 + S0..S{args.until} outputs -> {out_dir}")
    print("Stage timings (ms):", st["timings_ms"])
    if args.until >= 6:
        print(
            f"Mode={st['wall_mode']}, learned_widths={st['learned_widths_mm']} mm, "
            f"alpha={st['estimated_light_alpha_deg']}d"
        )
    if args.until >= 9:
        rep = st["damage_report"]
        print(
            f"Structural Damage: {rep['structural_damage_min_pct']:.2f}% .. "
            f"{rep['structural_damage_max_pct']:.2f}% ({rep['confirmed_damage_mm2']} mm2)"
        )
        print(
            f"Surface Scratches: {rep['surface_scratch_pct']:.2f}% ({rep['surface_scratch_mm2']} mm2) | "
            f"Rust(excl)={rep['rust_excluded_pct']}% | Markings={rep['marking_sticker_pct']}%"
        )
        print(f"Defects count: {len(rep['defects'])}")


if __name__ == "__main__":
    main()
