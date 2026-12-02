"""
Stage 9 — Multi-Evidence 3-State Fusion & Metric Damage Report
==============================================================
Combines the 4 evidence channels from Stage 8 using the safety-first 3-state
decision protocol (Step 8 of pipeline spec):

Three structural states:
    0: OK               — matches the clean wall model (or excluded non-damage like pure rust)
    1: CONFIRMED_DAMAGE — >= 2 structural channels agree in the same connected neighbourhood,
                          OR 1 channel provides unmistakable physical proof:
                            * Strong Void (puncture darker than shadow floor + rim deformation)
                            * Severe Geometry kink (>= 12 mm rib deflection)
                            * High-energy dipolar Photometry dent (both +3.5z highlight & -3.0z shadow,
                              or |z| >= 4.5 over >= 350 mm^2)
    2: CANNOT_JUDGE     — single-channel moderate anomaly, ambiguous dark paint without rim
                          buckling, or large sticker/saturated region hiding the rib geometry.

Separate Surface Report:
    - Surface Scratches (`scratch_mm2`, `scratch_pct`) are reported in their own field
      so cosmetic paint scrapes never inflate structural dent/hole percentages!

Metric Output Range:
    - `structural_damage_min_pct` = CONFIRMED_DAMAGE area / inspected_wall_area
    - `structural_damage_max_pct` = (CONFIRMED_DAMAGE + CANNOT_JUDGE) / inspected_wall_area
"""
import cv2
import numpy as np


from stages import CLASS_NAMES


def run(s8):
    h, w = s8["height"], s8["width"]
    scale = s8["decoded_scale_mm_px"]
    px_area_mm2 = scale * scale
    total_area_mm2 = h * w * px_area_mm2

    pyr = s8.get("_work_pyr", 1)
    work_pack = s8.get("_work_masks")
    if pyr > 1 and work_pack is not None:
        geom, photo, void_s, void_a, scratch_w, rust_w, mark_w, sat_w, z_resid, w_scale = work_pack
        lbl_col = s8["decoded_labels"][::pyr]
    else:
        pyr = 1
        geom = s8["geom_mask"]
        photo = s8["photo_mask"]
        void_s = s8["void_strong_mask"]
        void_a = s8["void_ambig_mask"]
        scratch_w = s8["scratch_mask"]
        rust_w = s8["rust_mask"]
        mark_w = s8["marking_mask"]
        sat_w = s8["saturated_mask"]
        z_resid = s8["z_resid"]
        w_scale = scale
        lbl_col = s8["decoded_labels"]

    hw, ww = geom.shape
    w_px_area_mm2 = w_scale * w_scale

    union_cand = geom | photo | void_s | void_a
    confirmed_w = np.zeros((hw, ww), dtype=bool)
    cannot_judge_w = np.zeros((hw, ww), dtype=bool)
    defects = []

    if np.any(union_cand):
        prox_px = min(25, max(3, int(round(12.0 / w_scale)) | 1))
        prox_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (prox_px, prox_px))
        geom_near = cv2.dilate(geom.astype(np.uint8), prox_ker) > 0
        photo_near = cv2.dilate(photo.astype(np.uint8), prox_ker) > 0
        void_near = cv2.dilate((void_s | void_a).astype(np.uint8), prox_ker) > 0

        merge_px = min(19, max(3, int(round(8.0 / w_scale)) | 1))
        merged_u8 = cv2.morphologyEx(union_cand.astype(np.uint8), cv2.MORPH_CLOSE,
                                     cv2.getStructuringElement(cv2.MORPH_RECT, (merge_px, merge_px)))
        num_c, comp_lbl, stats_c, _ = cv2.connectedComponentsWithStats(merged_u8, connectivity=8)
        has_severe_geom_trace = any(t["max_dev_mm"] >= 12.0 for t in s8["edge_traces"])

        for cid in range(1, num_c):
            bx = int(stats_c[cid, cv2.CC_STAT_LEFT])
            by = int(stats_c[cid, cv2.CC_STAT_TOP])
            bw_c = int(stats_c[cid, cv2.CC_STAT_WIDTH])
            bh_c = int(stats_c[cid, cv2.CC_STAT_HEIGHT])

            comp_box = comp_lbl[by:by + bh_c, bx:bx + bw_c] == cid
            comp = comp_box & union_cand[by:by + bh_c, bx:bx + bw_c]
            area_px_w = int(comp.sum())
            area_mm2 = area_px_w * w_px_area_mm2
            if area_mm2 < 45.0:
                continue

            has_void_s = bool(np.any(void_s[by:by + bh_c, bx:bx + bw_c] & comp_box))
            has_void_a = bool(np.any(void_a[by:by + bh_c, bx:bx + bw_c] & comp_box))
            has_geom = bool(np.any(geom[by:by + bh_c, bx:bx + bw_c] & comp_box))
            has_photo = bool(np.any(photo[by:by + bh_c, bx:bx + bw_c] & comp_box))

            n_channels = int(has_geom) + int(has_photo) + int(has_void_s or has_void_a)
            if n_channels == 1:
                if has_photo and bool(np.any(geom_near[by:by + bh_c, bx:bx + bw_c] & comp_box)):
                    n_channels = 2
                elif has_geom and bool(np.any((photo_near[by:by + bh_c, bx:bx + bw_c] | void_near[by:by + bh_c, bx:bx + bw_c]) & comp_box)):
                    n_channels = 2

            z_vals = z_resid[by:by + bh_c, bx:bx + bw_c][comp_box]
            is_dipolar_dent = has_photo and (float(z_vals.max()) >= 3.2 and float(z_vals.min()) <= -2.6) and area_mm2 >= 250.0
            is_severe_dent = has_photo and (float(np.percentile(np.abs(z_vals), 95)) >= 4.8) and area_mm2 >= 320.0
            is_severe_geom = has_geom and has_severe_geom_trace

            if has_void_s or (n_channels >= 2) or is_dipolar_dent or is_severe_dent or is_severe_geom:
                state = "CONFIRMED_DAMAGE"
                confirmed_w[by:by + bh_c, bx:bx + bw_c] |= comp
                if has_void_s or (has_void_a and n_channels >= 2):
                    dtype = "hole_or_tear"
                    conf = 0.92 if (has_void_s and n_channels >= 2) else 0.84
                else:
                    dtype = "dent_or_bulge"
                    conf = 0.88 if n_channels >= 2 else 0.76
            else:
                state = "CANNOT_JUDGE"
                cannot_judge_w[by:by + bh_c, bx:bx + bw_c] |= comp
                dtype = "ambiguous_void" if has_void_a else "uncertain_deformation"
                conf = 0.45

            col_idx = np.clip(bx + np.where(comp)[1], 0, len(lbl_col) - 1)
            dom_cls_id = int(np.bincount(lbl_col[col_idx], minlength=4).argmax())
            raw_w = s8.get("raw_width", w)
            raw_h = s8.get("raw_height", h)
            rx_scale = float(raw_w) / float(max(w, 1))
            ry_scale = float(raw_h) / float(max(h, 1))
            wx, wy = int(bx * pyr), int(by * pyr)
            ww_b, wh_b = int(min(w - wx, bw_c * pyr)), int(min(h - wy, bh_c * pyr))
            defects.append({
                "id": len(defects) + 1,
                "state": state,
                "type": dtype,
                "rib_part": CLASS_NAMES[dom_cls_id],
                "bbox_px": [wx, wy, ww_b, wh_b],
                "bbox_raw_px": [
                    int(round(wx * rx_scale)),
                    int(round(wy * ry_scale)),
                    int(round(ww_b * rx_scale)),
                    int(round(wh_b * ry_scale)),
                ],
                "area_mm2": round(area_mm2, 1),
                "channels_agreed": n_channels,
                "confidence": conf,
            })

    if pyr == 1:
        confirmed_mask = confirmed_w
        cannot_judge_mask = cannot_judge_w
    else:
        confirmed_mask = (
            cv2.resize(confirmed_w.view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).view(bool)
            if np.any(confirmed_w) else np.zeros((h, w), dtype=bool)
        )
        cannot_judge_mask = (
            cv2.resize(cannot_judge_w.view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).view(bool)
            if np.any(cannot_judge_w) else np.zeros((h, w), dtype=bool)
        )

    # Fast SIMD countNonZero on compact working grid (avoids 6 full-frame 2-MP Python boolean sums!)
    def _nz_area(m_w):
        return float(cv2.countNonZero(np.ascontiguousarray(m_w.view(np.uint8)))) * w_px_area_mm2

    hidden_mm2 = _nz_area(sat_w)
    inspectable_mm2 = max(total_area_mm2 - hidden_mm2, 1e-3)

    conf_mm2 = _nz_area(confirmed_w)
    unc_mm2 = _nz_area(cannot_judge_w)
    scr_mm2 = _nz_area(scratch_w)
    rust_mm2 = _nz_area(rust_w & (~confirmed_w))
    mark_mm2 = _nz_area(mark_w)

    report = {
        "wall_mode": s8.get("wall_mode", "CORRUGATED"),
        "total_frame_area_mm2": round(total_area_mm2, 1),
        "inspectable_area_mm2": round(inspectable_mm2, 1),
        "hidden_saturated_pct": round(100.0 * hidden_mm2 / total_area_mm2, 2),
        # Structural damage range (Confirmed .. Confirmed + Cannot Judge)
        "confirmed_damage_mm2": round(conf_mm2, 1),
        "cannot_judge_mm2": round(unc_mm2, 1),
        "structural_damage_min_pct": round(100.0 * conf_mm2 / inspectable_mm2, 2),
        "structural_damage_max_pct": round(100.0 * (conf_mm2 + unc_mm2) / inspectable_mm2, 2),
        # Separate surface damage (scratches) & excluded non-damage
        "surface_scratch_mm2": round(scr_mm2, 1),
        "surface_scratch_pct": round(100.0 * scr_mm2 / inspectable_mm2, 2),
        "rust_excluded_pct": round(100.0 * rust_mm2 / total_area_mm2, 2),
        "marking_sticker_pct": round(100.0 * mark_mm2 / total_area_mm2, 2),
        "needs_human_review": bool((unc_mm2 / inspectable_mm2 > 0.03) or (s8["decode_confidence"] < 0.25)),
        "defects": defects,
    }

    out = {k: v for k, v in s8.items() if not k.startswith("_work_")}
    out.update({
        "confirmed_damage_mask": confirmed_mask,
        "cannot_judge_mask": cannot_judge_mask,
        "damage_report": report,
    })
    return out


def render_debug(s9):
    h, w = s9["height"], s9["width"]
    disp_w = max(280, w * 4)
    sx = disp_w / w
    disp_h = min(440, max(220, int(round(h * min(sx, 1.4)))))
    sy = disp_h / h

    orig_vis = cv2.resize(s9["bgr"], (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    vis = orig_vis.copy()

    # Semi-transparent overlays:
    #   Red    = CONFIRMED_DAMAGE (holes / dents)
    #   Yellow = CANNOT_JUDGE (uncertain)
    #   Pink   = Surface Scratches (separate metric)
    overlay = vis.copy()
    m_conf = cv2.resize(s9["confirmed_damage_mask"].astype(np.uint8), (disp_w, disp_h), interpolation=cv2.INTER_NEAREST) > 0
    m_unc = cv2.resize(s9["cannot_judge_mask"].astype(np.uint8), (disp_w, disp_h), interpolation=cv2.INTER_NEAREST) > 0
    m_scr = cv2.resize(s9["scratch_mask"].astype(np.uint8), (disp_w, disp_h), interpolation=cv2.INTER_NEAREST) > 0

    overlay[m_scr] = (230, 80, 230)
    overlay[m_unc] = (0, 220, 255)
    overlay[m_conf] = (30, 30, 255)
    vis = cv2.addWeighted(vis, 0.52, overlay, 0.48, 0)

    # Draw bounding boxes & labels for each structural defect
    rep = s9["damage_report"]
    for d in rep["defects"]:
        bx, by, bw_b, bh_b = d["bbox_px"]
        p0 = (max(0, int(round(bx * sx)) - 2), max(0, int(round(by * sy)) - 2))
        p1 = (min(disp_w - 1, int(round((bx + bw_b) * sx)) + 2), min(disp_h - 1, int(round((by + bh_b) * sy)) + 2))
        col = (40, 50, 255) if d["state"] == "CONFIRMED_DAMAGE" else (0, 225, 255)
        cv2.rectangle(vis, p0, p1, col, 2)
        lbl_txt = f"{d['type']} ({d['area_mm2']:.0f}mm2)"
        cv2.putText(vis, lbl_txt, (max(2, p0[0]), max(14, p0[1] - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

    # Draw subtle rib boundaries
    for e in s9["decoded_edges"]:
        xd = int(round((e["x_subpx"] + 0.5) * sx))
        cv2.line(vis, (xd, 0), (xd, disp_h - 1), (200, 200, 200), 1, cv2.LINE_AA)

    sep = np.full((disp_h, 5, 3), 65, dtype=np.uint8)
    body = np.hstack([orig_vis, sep, vis])
    bw_tot = max(body.shape[1], 420)
    canvas = np.full((disp_h + 62, bw_tot, 3), 20, dtype=np.uint8)
    canvas[62:, :body.shape[1]] = body

    rng_str = f"{rep['structural_damage_min_pct']:.2f}% .. {rep['structural_damage_max_pct']:.2f}%"
    cv2.putText(canvas, f"S9 Fusion Report: Structural Damage = {rng_str}  ({rep['confirmed_damage_mm2']:.0f} mm2 confirmed)",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Surface Scratches = {rep['surface_scratch_pct']:.2f}% ({rep['surface_scratch_mm2']:.0f} mm2) | Rust(excl)={rep['rust_excluded_pct']:.1f}% | Markings={rep['marking_sticker_pct']:.1f}%",
                (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (175, 220, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RED = Confirmed (Hole/Dent)   YELLOW = Cannot Judge   PINK = Scratch   (Rust & Stickers excluded!)",
                (6, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (150, 240, 170), 1, cv2.LINE_AA)
    return canvas
