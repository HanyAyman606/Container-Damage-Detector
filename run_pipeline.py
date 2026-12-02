#!/usr/bin/env python3
"""
run_pipeline.py
===============
Stage-by-stage runner & visual debugger for the Container Accuracy Pipeline (S0..S9).

Usage examples
--------------
    # Run full pipeline S0..S9 on one frame and save debug PNGs + JSON report
    python run_pipeline.py out/gate_damaged/frame_0160.png --until 9

    # Stop at any intermediate stage (e.g. Stage 6 self-calibration)
    python run_pipeline.py out/gate_clean/frame_0020.png --until 6

    # Evaluate across a folder of frames (shares a Stage-6 ContainerSession across frames!)
    python run_pipeline.py out/gate_damaged --until 9 --stride 5 --out out/eval_s9_damaged
"""
import argparse
import glob
import json
import os
import time
import cv2
import numpy as np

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


STAGE_LIST = [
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


def run_single_image(img_path, until_stage=9, out_dir=None, mm_per_px=None,
                     roi=None, gt_labels=None, session=None):
    state = None
    timings_ms = {}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for st_num, st_name, run_fn, dbg_fn in STAGE_LIST:
        if st_num > until_stage:
            break
        t0 = time.perf_counter()
        if st_num == 0:
            state = run_fn(img_path, mm_per_px=mm_per_px, roi=roi)
        elif st_num == 6:
            state = run_fn(state, session=session)
        else:
            state = run_fn(state)
        timings_ms[st_name] = round((time.perf_counter() - t0) * 1000.0, 2)

        if out_dir:
            if st_num in (5, 6):
                vis = dbg_fn(state, gt_labels=gt_labels)
            else:
                vis = dbg_fn(state)
            cv2.imwrite(os.path.join(out_dir, f"{st_name}.png"), vis)

    state["timings_ms"] = timings_ms
    if out_dir and until_stage >= 5:
        summary = {
            "image": img_path,
            "width_px": state["width"],
            "height_px": state["height"],
            "wall_mode": state.get("wall_mode", "CORRUGATED"),
            "decoded_scale_mm_px": state["decoded_scale_mm_px"],
            "decoded_phase_mm": state["decoded_phase_mm"],
            "estimated_light_alpha_deg": state["estimated_light_alpha_deg"],
            "decode_confidence": state["decode_confidence"],
            "learned_widths_mm": state.get("learned_widths_mm"),
            "class_means_log": state["class_means_log"],
            "segments": state["decoded_segments"],
            "edges": state["decoded_edges"],
            "damage_report": state.get("damage_report"),
            "timings_ms": timings_ms,
        }
        if gt_labels is not None and len(gt_labels) == state["width"]:
            pred = state["decoded_labels"]
            summary["gt_column_accuracy_pct"] = round(100.0 * float((pred == gt_labels).mean()), 2)
            tol_ok = (pred == gt_labels).copy()
            tol_ok[1:] |= (pred[1:] == gt_labels[:-1])
            tol_ok[:-1] |= (pred[:-1] == gt_labels[1:])
            summary["gt_accuracy_1px_tol_pct"] = round(100.0 * float(tol_ok.mean()), 2)
        with open(os.path.join(out_dir, "pipeline_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return state


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="single image path OR folder of simulated frames")
    ap.add_argument("--until", type=int, default=9, choices=list(range(10)),
                    help="run stages 0..N (default: 9)")
    ap.add_argument("--out", default=None, help="output directory for debug images")
    ap.add_argument("--mm-per-px", type=float, default=None, help="override nominal mm/px")
    ap.add_argument("--roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="optional crop before Stage 0")
    ap.add_argument("--stride", type=int, default=10,
                    help="when input is a folder, evaluate every Nth frame (1 = all)")
    ap.add_argument("--no-session", action="store_true",
                    help="disable cross-frame Stage-6 session calibration on folders")
    args = ap.parse_args()

    if os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, "frame_*.png")))
        if not files:
            raise SystemExit(f"No frame_*.png found in {args.input}")
        gt_npz_path = os.path.join(args.input, "gt_labels.npz")
        gt_archive = np.load(gt_npz_path) if os.path.isfile(gt_npz_path) else None

        base_out = args.out or os.path.join("out", f"pipeline_s{args.until}_" + os.path.basename(os.path.normpath(args.input)))
        os.makedirs(base_out, exist_ok=True)

        selected = files[::max(1, args.stride)]
        session = None if args.no_session else s6_self_calibrate.create_session()
        accs, accs_tol, confs, total_ms = [], [], [], []
        dmg_mins, dmg_maxs, scr_pcts = [], [], []
        montage_tiles = []

        for idx, fp in enumerate(selected):
            stem = os.path.splitext(os.path.basename(fp))[0]
            gt = gt_archive[stem] if (gt_archive is not None and stem in gt_archive) else None
            save_sub = os.path.join(base_out, stem) if idx < 10 else None
            st = run_single_image(fp, until_stage=args.until, out_dir=save_sub,
                                  mm_per_px=args.mm_per_px, roi=args.roi,
                                  gt_labels=gt, session=session)
            total_ms.append(sum(st["timings_ms"].values()))
            if args.until >= 5:
                confs.append(st["decode_confidence"])
                if gt is not None and len(gt) == st["width"]:
                    pred = st["decoded_labels"]
                    accs.append(100.0 * float((pred == gt).mean()))
                    tol_ok = (pred == gt).copy()
                    tol_ok[1:] |= (pred[1:] == gt[:-1])
                    tol_ok[:-1] |= (pred[:-1] == gt[1:])
                    accs_tol.append(100.0 * float(tol_ok.mean()))
            if args.until >= 9 and "damage_report" in st:
                rep = st["damage_report"]
                dmg_mins.append(rep["structural_damage_min_pct"])
                dmg_maxs.append(rep["structural_damage_max_pct"])
                scr_pcts.append(rep["surface_scratch_pct"])
            if len(montage_tiles) < 8:
                if args.until >= 9:
                    montage_tiles.append(s9_fusion_report.render_debug(st))
                elif args.until >= 6:
                    montage_tiles.append(s6_self_calibrate.render_debug(st, gt_labels=gt))
                elif args.until >= 5:
                    montage_tiles.append(s5_decode.render_debug(st, gt_labels=gt))

        if montage_tiles:
            mh = max(t.shape[0] for t in montage_tiles)
            padded = []
            for t in montage_tiles:
                padded.append(cv2.copyMakeBorder(t, 0, mh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)))
                padded.append(np.full((mh, 6, 3), 65, dtype=np.uint8))
            cv2.imwrite(os.path.join(base_out, f"s{args.until}_montage.png"), np.hstack(padded[:-1]))

        print(f"Processed {len(selected)}/{len(files)} frames -> {base_out}")
        print(f"Mean runtime (S0..S{args.until}): {np.mean(total_ms):.2f} ms / frame")
        if session is not None and session["locked_alpha_deg"] is not None:
            print(f"Session locked alpha={session['locked_alpha_deg']:+.1f} deg, learned widths={session['learned_widths_mm']} mm")
        if accs:
            print(f"Exact 4-class column accuracy : mean={np.mean(accs):.1f}%  median={np.median(accs):.1f}%  min={np.min(accs):.1f}%")
            print(f"1-px boundary-tol accuracy    : mean={np.mean(accs_tol):.1f}%  median={np.median(accs_tol):.1f}%")
        if dmg_mins:
            print(f"Structural damage % across frames: mean_min={np.mean(dmg_mins):.2f}% .. mean_max={np.mean(dmg_maxs):.2f}%  (max frame={np.max(dmg_mins):.2f}%)")
            print(f"Surface scratch % across frames  : mean={np.mean(scr_pcts):.2f}%  (max frame={np.max(scr_pcts):.2f}%)")
    else:
        stem = os.path.splitext(os.path.basename(args.input))[0]
        parent = os.path.dirname(os.path.abspath(args.input))
        gt_npz_path = os.path.join(parent, "gt_labels.npz")
        gt = None
        if os.path.isfile(gt_npz_path):
            arc = np.load(gt_npz_path)
            if stem in arc:
                gt = arc[stem]
        out_dir = args.out or os.path.join("out", "debug_" + stem)
        st = run_single_image(args.input, until_stage=args.until, out_dir=out_dir,
                              mm_per_px=args.mm_per_px, roi=args.roi, gt_labels=gt)
        print(f"Saved S0..S{args.until} debug images -> {out_dir}")
        print("Stage timings (ms):", st["timings_ms"])
        if args.until >= 6:
            print(f"Mode={st['wall_mode']}, learned_widths={st['learned_widths_mm']} mm, alpha={st['estimated_light_alpha_deg']}d")
        if args.until >= 9:
            rep = st["damage_report"]
            print(f"Structural Damage: {rep['structural_damage_min_pct']:.2f}% .. {rep['structural_damage_max_pct']:.2f}% ({rep['confirmed_damage_mm2']} mm2)")
            print(f"Surface Scratches: {rep['surface_scratch_pct']:.2f}% ({rep['surface_scratch_mm2']} mm2) | Rust(excl)={rep['rust_excluded_pct']}% | Markings={rep['marking_sticker_pct']}%")
            print("Defects:", rep["defects"])


if __name__ == "__main__":
    main()
