"""
Stage 8 — Four Physical Evidence Channels (Geometry, Photometry, Voids, Scratches)
==================================================================================
Evaluates unexplained anomalies from Stage 7 across four independent physical cues:

1. Geometry (`geom_mask`):
   - Traces each visible vertical rib edge row-by-row and fits a robust Theil-Sen
     straight line (automatically cancelling linear camera tilt / rolling-shutter lean!).
   - Flags local horizontal rib bending (>= 7.5 mm & >= 1.6 px) or local crease breaks
     where a strong rib edge vanishes across a vertical dent crease.
   - Needs NO rust mask because rust does not bend steel!
2. Photometry (`photo_mask` — Dents & Bulges):
   - Paint-coloured 2-D shading anomalies (|z_resid| >= 3.0 & |resid| >= 0.22)
     outside text/stickers and pure flat rust, filtered by physical area (>= 160 mm^2).
3. Voids / Holes & Tears (`void_strong_mask`, `void_ambig_mask`):
   - Pixels darker than the physical away-web shadow floor with a sharp border.
   - Checks the surrounding 15 mm ring for 3D rim deformation / torn highlight / stress
     to separate genuine punctures from flat black painted lettering!
4. Surface Scratches (`scratch_mask` — reported separately from structural damage!):
   - Thin, elongated high-frequency paint scrapes (morphological top-hat / black-hat,
     aspect ratio >= 3.2) away from rib bends and painted text.
"""
import cv2
import numpy as np


def _theil_sen_line(ys, xs):
    """Robust straight-line fit x = m * y + c resistant to up to 50% local dent outliers."""
    n = len(ys)
    if n < 6:
        med_x = float(np.median(xs)) if n else 0.0
        return 0.0, med_x
    # Split into top third and bottom third for fast, outlier-proof median slope
    k = max(2, n // 3)
    y_top, x_top = ys[:k], xs[:k]
    y_bot, x_bot = ys[-k:], xs[-k:]
    dy = float(np.median(y_bot) - np.median(y_top))
    if abs(dy) < 5.0:
        return 0.0, float(np.median(xs))
    m = float(np.median(x_bot) - np.median(x_top)) / dy
    # Clamp slope to realistic camera/rolling-shutter lean (< ~5 deg)
    m = float(np.clip(m, -0.09, 0.09))
    c = float(np.median(xs - m * ys))
    return m, c


def _trace_geometry_channel(s7, mark_dil_full=None):
    h, w = s7["height"], s7["width"]
    scale = s7["decoded_scale_mm_px"]
    gx_log = s7["gx_log"]
    gy_log = s7["gy_log"]
    if mark_dil_full is None:
        mark_dil_full = cv2.dilate(s7["marking_candidate"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    geom_mask = np.zeros((h, w), dtype=bool)
    edge_traces = []
    if s7.get("wall_mode") == "FLAT_PANEL":
        return geom_mask, edge_traces

    search_px = max(3, int(round(22.0 / scale)))
    bend_thresh_px = max(1.65, 7.5 / scale)
    strip_half_px = max(2, int(round(10.0 / scale)))
    rows_arange = np.arange(h)
    rows_f32 = rows_arange.astype(np.float32)

    for e in s7["decoded_edges"]:
        # Only trace optically visible bends (skip shadow-merged invisible boundaries)
        if abs(e["grad_val"]) < 0.042:
            continue
        xb = int(e["x_px"])
        pol = float(e["polarity"])
        x_lo = max(1, xb - search_px)
        x_hi = min(w - 2, xb + search_px)
        if x_hi - x_lo < 2:
            continue

        # Smooth ONLY the narrow rib strip in Y/X instead of blurring the entire 2-MP frame!
        pad_lo = max(0, x_lo - 1)
        pad_hi = min(w, x_hi + 2)
        strip_blur = cv2.GaussianBlur(gx_log[:, pad_lo:pad_hi], (3, 9), 0)
        off = x_lo - pad_lo
        sub = pol * strip_blur[:, off:off + (x_hi - x_lo + 1)]
        pk_local = np.argmax(sub, axis=1)
        pk_val = sub[rows_arange, pk_local]
        pk_x = x_lo + pk_local

        med_strength = float(np.median(pk_val))
        if med_strength < 0.030:
            continue

        # Sub-pixel parabolic refinement per row
        valid_rows = (pk_val >= 0.38 * med_strength) & (~mark_dil_full[rows_arange, pk_x])
        ys = np.where(valid_rows)[0]
        if len(ys) < max(12, h // 6):
            continue

        xs_sub = pk_x[ys].astype(np.float32)
        loc_c = np.clip(pk_x[ys] - pad_lo, 1, strip_blur.shape[1] - 2)
        ym1 = pol * strip_blur[ys, loc_c - 1]
        y0 = pol * strip_blur[ys, loc_c]
        yp1 = pol * strip_blur[ys, loc_c + 1]
        denom = ym1 - 2.0 * y0 + yp1
        good_p = (pk_x[ys] >= 1) & (pk_x[ys] <= w - 2) & (denom < -1e-6)
        xs_sub[good_p] = pk_x[ys][good_p] + np.clip(0.5 * (ym1[good_p] - yp1[good_p]) / denom[good_p], -0.5, 0.5)

        m, c = _theil_sen_line(ys.astype(np.float32), xs_sub)
        x_fit_all = m * rows_f32 + c
        devs_px = np.abs(xs_sub - (m * ys + c))

        bent_rows = ys[devs_px >= bend_thresh_px]
        if len(bent_rows) >= 4:
            row_flag = np.zeros(h, dtype=np.uint8)
            row_flag[bent_rows] = 1
            row_flag = cv2.morphologyEx(row_flag[:, None], cv2.MORPH_OPEN, np.ones((4, 1), np.uint8))[:, 0]
            for r in np.where(row_flag > 0)[0]:
                cx = int(round(x_fit_all[r]))
                geom_mask[r, max(0, cx - strip_half_px):min(w, cx + strip_half_px + 1)] = True

        # Crease break: compute |gy| ONLY inside the 5-px boundary band!
        gy_band = np.max(np.abs(gy_log[:, max(0, xb - 2):min(w, xb + 3)]), axis=1)
        broken = (pk_val < 0.25 * med_strength) & (gy_band > 0.08) & (~mark_dil_full[:, min(xb, w - 1)])
        margin_y = max(3, int(0.04 * h))
        broken[:margin_y] = False
        broken[-margin_y:] = False
        if broken.sum() >= 4:
            for r in np.where(broken)[0]:
                cx = int(round(x_fit_all[r]))
                geom_mask[r, max(0, cx - strip_half_px):min(w, cx + strip_half_px + 1)] = True

        edge_traces.append({
            "x_px": xb,
            "slope": round(m, 5),
            "intercept": round(c, 2),
            "max_dev_mm": round(float(devs_px.max() * scale) if len(devs_px) else 0.0, 2),
            "bent_rows": int(len(bent_rows)),
            "broken_rows": int(broken.sum()),
        })

    for wa in s7.get("width_anomalies", []):
        if abs(wa["dev_pct"]) >= 26.0:
            s_x, e_x = wa["start_px"], wa["end_px"]
            active_rows = np.abs(s7["z_resid"][:, s_x:e_x]) >= 2.2
            geom_mask[:, s_x:e_x] |= active_rows

    return geom_mask, edge_traces


def _filter_blobs_by_mm2(binary_mask, scale_mm_px, min_mm2):
    min_px = max(4, int(np.ceil(min_mm2 / max(scale_mm_px ** 2, 1e-4))))
    if not np.any(binary_mask):
        return np.zeros_like(binary_mask, dtype=bool), []
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    if num <= 1:
        return np.zeros_like(binary_mask, dtype=bool), []
    keep = np.zeros(num, dtype=bool)
    blobs = []
    for cid in range(1, num):
        area_px = int(stats[cid, cv2.CC_STAT_AREA])
        if area_px >= min_px:
            keep[cid] = True
            blobs.append({
                "x": int(stats[cid, cv2.CC_STAT_LEFT]),
                "y": int(stats[cid, cv2.CC_STAT_TOP]),
                "w": int(stats[cid, cv2.CC_STAT_WIDTH]),
                "h": int(stats[cid, cv2.CC_STAT_HEIGHT]),
                "area_px": area_px,
                "area_mm2": round(area_px * (scale_mm_px ** 2), 1),
            })
    out = keep[labels] if blobs else np.zeros_like(binary_mask, dtype=bool)
    return out, blobs


def run(s7, min_dent_mm2=160.0, min_hole_mm2=45.0, min_scratch_mm2=65.0):
    h, w = s7["height"], s7["width"]
    scale = s7["decoded_scale_mm_px"]

    # Adaptive working-grid pyramid on high-res cameras (pyr=1 for <=650px, ~1.5 mm/px for HD/Full-HD!)
    if max(h, w) > 650:
        pyr = max(2, int(round(1.5 / max(scale, 0.15)))) if scale < 0.85 else 2
    else:
        pyr = 1

    if pyr == 1:
        mark_dil_full = cv2.dilate(s7["marking_candidate"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        rust_full = s7["rust_candidate"] & (~mark_dil_full)
        geom_mask, edge_traces = _trace_geometry_channel(s7, mark_dil_full=mark_dil_full)

        hw, ww = h, w
        w_scale = scale
        z_w = s7["z_resid"]
        rs_w = s7["resid_smooth"]
        lum_w = s7["lum_lin"]
        gray_w = s7["gray_u8"]
        gy_w = s7["gy_log"]
        sat_w = s7["saturated_mask"]
        mark_w = mark_dil_full
        rust_w = rust_full
        geom_w = geom_mask
    else:
        clut_w = s7.get("_clutter_work")
        if s7.get("_clutter_pyr") == pyr and clut_w is not None:
            rust_sub, mark_sub = clut_w
        else:
            rust_sub = s7["rust_candidate"][::pyr, ::pyr]
            mark_sub = s7["marking_candidate"][::pyr, ::pyr]
        k_md = max(3, (5 // pyr) | 1)
        mark_w = cv2.dilate(mark_sub.view(np.uint8), np.ones((k_md, k_md), np.uint8)).view(bool)
        rust_w = rust_sub & (~mark_w)
        mark_dil_full = cv2.resize(mark_w.view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).view(bool)
        rust_full = cv2.resize(rust_w.view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).view(bool)

        geom_mask, edge_traces = _trace_geometry_channel(s7, mark_dil_full=mark_dil_full)

        z_w = s7["z_resid"][::pyr, ::pyr]
        rs_w = s7["resid_smooth"][::pyr, ::pyr]
        lum_w = s7["lum_lin"][::pyr, ::pyr]
        gray_w = s7["gray_u8"][::pyr, ::pyr]
        gy_w = s7["gy_log"][::pyr, ::pyr]
        sat_w = s7["saturated_mask"][::pyr, ::pyr]
        geom_w = geom_mask[::pyr, ::pyr]
        hw, ww = z_w.shape
        w_scale = scale * pyr

    # --- Channel 3: Voids / Holes & Tears ---
    lum_sub = lum_w[::max(1, hw // 128), ::max(1, ww // 128)]
    p10_lum = float(np.percentile(lum_sub, 10))
    raw_void = (gray_w <= 28) & (lum_w <= max(0.008, 0.32 * p10_lum)) & (rs_w <= -0.60) & (~sat_w)
    raw_void_clean, _ = _filter_blobs_by_mm2(raw_void, w_scale, min_hole_mm2)

    void_strong_w = np.zeros((hw, ww), dtype=bool)
    void_ambig_w = np.zeros((hw, ww), dtype=bool)
    if np.any(raw_void_clean):
        num_v, lbl_v, stats_v, _ = cv2.connectedComponentsWithStats(raw_void_clean.astype(np.uint8), connectivity=8)
        ring_px = min(21, max(2, int(round(15.0 / w_scale))))
        ring_ker = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * ring_px + 1, 2 * ring_px + 1))

        for cid in range(1, num_v):
            bx = int(stats_v[cid, cv2.CC_STAT_LEFT])
            by = int(stats_v[cid, cv2.CC_STAT_TOP])
            bw_c = int(stats_v[cid, cv2.CC_STAT_WIDTH])
            bh_c = int(stats_v[cid, cv2.CC_STAT_HEIGHT])
            x0, y0 = max(0, bx - ring_px - 1), max(0, by - ring_px - 1)
            x1, y1 = min(ww, bx + bw_c + ring_px + 1), min(hw, by + bh_c + ring_px + 1)

            comp_roi = lbl_v[y0:y1, x0:x1] == cid
            ring_roi = (cv2.dilate(comp_roi.astype(np.uint8), ring_ker) > 0) & (~comp_roi)
            has_ring = bool(ring_roi.any())
            has_highlight_rim = bool(np.any((z_w[y0:y1, x0:x1][ring_roi] >= 2.3) & (~mark_w[y0:y1, x0:x1][ring_roi]))) if has_ring else False
            has_geom_or_stress = bool(np.any(geom_w[y0:y1, x0:x1][ring_roi] | rust_w[y0:y1, x0:x1][ring_roi])) if has_ring else False
            area_c = float(stats_v[cid, cv2.CC_STAT_AREA])
            fill_ratio = area_c / float(max(1, bw_c * bh_c))

            if has_highlight_rim or has_geom_or_stress or (fill_ratio > 0.55 and gray_w[y0:y1, x0:x1][comp_roi].min() <= 14):
                void_strong_w[y0:y1, x0:x1] |= comp_roi
            else:
                void_ambig_w[y0:y1, x0:x1] |= comp_roi

    # --- Channel 2: Photometry (Dents & Bulges along vertical ribs) ---
    gy_sub = np.abs(gy_w[::max(1, hw // 128), ::max(1, ww // 128)])
    gy_med = max(float(np.median(gy_sub)), 0.008)
    dent_bright = (z_w >= 3.1) & (rs_w >= 0.22) & (~mark_w) & (~sat_w)
    dent_dark = (z_w <= -3.1) & (rs_w <= -0.24) & (~mark_w) & (~rust_w) & (~raw_void_clean)
    raw_photo = dent_bright | dent_dark

    close_px = min(25, max(3, int(round(12.0 / w_scale)) | 1))
    ker_close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, close_px))
    photo_closed = cv2.morphologyEx(raw_photo.astype(np.uint8), cv2.MORPH_CLOSE, ker_close) > 0

    photo_cand, _ = _filter_blobs_by_mm2(photo_closed, w_scale, min_dent_mm2)
    photo_w = np.zeros((hw, ww), dtype=bool)
    if np.any(photo_cand):
        num_p, lbl_p, stats_p, _ = cv2.connectedComponentsWithStats(photo_cand.astype(np.uint8), connectivity=8)
        for cid in range(1, num_p):
            bx = int(stats_p[cid, cv2.CC_STAT_LEFT])
            by = int(stats_p[cid, cv2.CC_STAT_TOP])
            bw_c = int(stats_p[cid, cv2.CC_STAT_WIDTH])
            bh_c = int(stats_p[cid, cv2.CC_STAT_HEIGHT])
            comp_roi = lbl_p[by:by + bh_c, bx:bx + bw_c] == cid
            gy_vals = np.abs(gy_w[by:by + bh_c, bx:bx + bw_c][comp_roi])
            if float(np.percentile(gy_vals, 85)) >= max(2.0 * gy_med, 0.025):
                photo_w[by:by + bh_c, bx:bx + bw_c] |= comp_roi

    # --- Channel 4: Surface Scratches (thin elongated paint scrapes, kept separate!) ---
    k_scr = min(25, max(3, int(round(14.0 / w_scale)) | 1))
    se_scr = cv2.getStructuringElement(cv2.MORPH_RECT, (k_scr, k_scr))
    r_pos = np.clip(rs_w, np.float32(0.0), np.float32(3.0))
    r_neg = np.clip(-rs_w, np.float32(0.0), np.float32(3.0))
    tophat = cv2.morphologyEx(r_pos, cv2.MORPH_TOPHAT, se_scr)
    blackhat = cv2.morphologyEx(r_neg, cv2.MORPH_TOPHAT, se_scr)

    rib_edge_guard = np.zeros((hw, ww), dtype=bool)
    guard_half = max(2, int(round(2.0 / pyr)))
    for e in s7["decoded_edges"]:
        xb = int(round(e["x_px"] / float(pyr)))
        rib_edge_guard[:, max(0, xb - guard_half):min(ww, xb + guard_half + 1)] = True

    raw_scratch = ((tophat >= 0.24) | (blackhat >= 0.28)) & (~mark_w) & (~rib_edge_guard) & (~raw_void_clean) & (~rust_w)
    scratch_cand, _ = _filter_blobs_by_mm2(raw_scratch, w_scale, min_scratch_mm2)

    scratch_w = np.zeros((hw, ww), dtype=bool)
    if np.any(scratch_cand):
        contours, _ = cv2.findContours(scratch_cand.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if len(cnt) < 5:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            minor = max(min(rw, rh), 1.0)
            major = max(rw, rh)
            if (major / minor >= 3.2) and (minor * w_scale <= 11.0):
                cv2.drawContours(scratch_w.view(np.uint8), [cnt], -1, 1, cv2.FILLED)
        scratch_w &= (~photo_w)

    if pyr == 1:
        photo_mask = photo_w
        void_strong = void_strong_w
        void_ambig = void_ambig_w
        scratch_mask = scratch_w
    else:
        def _up(m_bool):
            if not np.any(m_bool):
                return np.zeros((h, w), dtype=bool)
            return cv2.resize(m_bool.view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).view(bool)
        photo_mask = _up(photo_w)
        void_strong = _up(void_strong_w)
        void_ambig = _up(void_ambig_w)
        scratch_mask = _up(scratch_w)

    out_d = {k: v for k, v in s7.items() if not k.startswith("_clutter_")}
    out_d.update({
        "geom_mask": geom_mask,
        "edge_traces": edge_traces,
        "photo_mask": photo_mask,
        "void_strong_mask": void_strong,
        "void_ambig_mask": void_ambig,
        "scratch_mask": scratch_mask,
        "rust_mask": rust_full,
        "marking_mask": mark_dil_full,
        "_work_pyr": pyr,
        "_work_masks": (geom_w, photo_w, void_strong_w, void_ambig_w, scratch_w, rust_w, mark_w, sat_w, z_w, w_scale) if pyr > 1 else None,
    })
    return out_d


def render_debug(s8):
    h, w = s8["height"], s8["width"]
    disp_w = max(125, w * 2)
    sx = disp_w / w
    sy = min(420, max(200, int(round(h * min(sx, 1.3))))) / h
    disp_h = int(round(h * sy))

    def make_panel(mask, color_bgr, title_short):
        base = (cv2.resize(s8["bgr"], (disp_w, disp_h), interpolation=cv2.INTER_AREA).astype(np.float32) * 0.42).astype(np.uint8)
        m_vis = cv2.resize(mask.astype(np.uint8), (disp_w, disp_h), interpolation=cv2.INTER_NEAREST) > 0
        base[m_vis] = color_bgr
        cv2.putText(base, title_short, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
        return base

    p_geom = make_panel(s8["geom_mask"], (0, 230, 255), "1.Geometry")
    # Draw fitted RANSAC/Theil-Sen edge lines on Geometry panel
    for tr in s8["edge_traces"]:
        x0 = int(round((tr["intercept"] + 0.5) * sx))
        x1 = int(round((tr["slope"] * (h - 1) + tr["intercept"] + 0.5) * sx))
        cv2.line(p_geom, (x0, 0), (x1, disp_h - 1), (80, 255, 80), 1, cv2.LINE_AA)

    p_photo = make_panel(s8["photo_mask"], (60, 120, 255), "2.Photometry")
    p_void = make_panel(s8["void_strong_mask"] | s8["void_ambig_mask"], (255, 255, 0), "3.Voids/Holes")
    p_scr = make_panel(s8["scratch_mask"], (255, 100, 255), "4.Scratches")

    sep = np.full((disp_h, 4, 3), 65, dtype=np.uint8)
    body = np.hstack([p_geom, sep, p_photo, sep, p_void, sep, p_scr])
    canvas = np.full((disp_h + 44, max(body.shape[1], 360), 3), 22, dtype=np.uint8)
    canvas[44:, :body.shape[1]] = body
    cv2.putText(canvas, "S8 Four Evidence Channels: 1.Geometry (Yellow) | 2.Photometry (Orange) | 3.Voids (Cyan) | 4.Scratches (Pink)",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (245, 245, 245), 1, cv2.LINE_AA)
    scale2 = s8["decoded_scale_mm_px"] ** 2
    cv2.putText(canvas, f"Areas (mm2): geom={s8['geom_mask'].sum()*scale2:.0f}  photo={s8['photo_mask'].sum()*scale2:.0f}  void={(s8['void_strong_mask']|s8['void_ambig_mask']).sum()*scale2:.0f}  scratch={s8['scratch_mask'].sum()*scale2:.0f}",
                (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (175, 220, 250), 1, cv2.LINE_AA)
    return canvas
