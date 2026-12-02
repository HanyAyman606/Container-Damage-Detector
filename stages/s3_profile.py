"""
Stage 3 — Multi-Band Robust 1-D Profile & Band Consensus Voting
===============================================================
1. Splits the frame into `n_bands` horizontal strips (default 12 -> ~200 mm each).
2. In each strip & column x, computes the WEIGHTED MEDIAN of:
   - zero-centred log-luminance (relative brightness along X, independent of colour offset!)
   - signed horizontal gradient d(log I)/dx
3. Band consensus voting: bands that disagree with the majority (because of a sticker,
   letter block, or local dent/hole) automatically receive lower consensus weight!
4. Outputs clean 1-D profiles (`prof_lum`, `prof_gx`) + per-column agreement confidence.
"""
import cv2
import numpy as np


def weighted_median_1d(values, weights):
    """Exact weighted median along 1-D array."""
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    total = w.sum()
    if total <= 1e-9:
        return float(np.median(v))
    order = np.argsort(v)
    v_s = v[order]
    c_w = np.cumsum(w[order])
    idx = int(np.searchsorted(c_w, 0.5 * total))
    return float(v_s[min(idx, len(v_s) - 1)])


def weighted_median_cols(mat_hw, w_hw):
    """Vectorised column-wise weighted median for shape (H_band, W)."""
    h_b, w_px = mat_hw.shape
    if h_b == 0:
        return np.zeros(w_px, dtype=np.float32)
    if h_b > 64:
        step_r = max(1, h_b // 48)
        mat_hw = mat_hw[::step_r, :]
        w_hw = w_hw[::step_r, :]
    order = np.argsort(mat_hw, axis=0)
    v_sorted = np.take_along_axis(mat_hw, order, axis=0)
    w_sorted = np.take_along_axis(w_hw, order, axis=0)
    cum_w = np.cumsum(w_sorted, axis=0)
    half_w = 0.5 * cum_w[-1:, :]
    idx = np.argmax(cum_w >= half_w, axis=0)
    zero_cols = cum_w[-1, :] <= 1e-8
    out = v_sorted[idx, np.arange(w_px)].astype(np.float32)
    if np.any(zero_cols):
        out[zero_cols] = np.median(mat_hw[:, zero_cols], axis=0).astype(np.float32)
    return out


def _weighted_median_3d(mat_bhw, w_bhw):
    """Single-call 3-D vectorised weighted median across axis=1 for all bands at once!"""
    nb, hb, wp = mat_bhw.shape
    order = np.argsort(mat_bhw, axis=1)
    v_s = np.take_along_axis(mat_bhw, order, axis=1)
    w_s = np.take_along_axis(w_bhw, order, axis=1)
    cum_w = np.cumsum(w_s, axis=1)
    idx = np.argmax(cum_w >= (0.5 * cum_w[:, -1:, :]), axis=1)
    b_ix = np.arange(nb)[:, None]
    x_ix = np.arange(wp)[None, :]
    out = v_s[b_ix, idx, x_ix].astype(np.float32)
    zero_mask = cum_w[:, -1, :] <= 1e-8
    if np.any(zero_mask):
        med_fb = np.median(mat_bhw, axis=1).astype(np.float32)
        out[zero_mask] = med_fb[zero_mask]
    return out


def _detect_top_concavity(log_lum, ax0, ay0, ax1, ay1):
    """Detect top-rail shadow crease and extract 1-D top concavity profile."""
    w = log_lum.shape[1]
    h_act = ay1 - ay0
    w_act = ax1 - ax0
    prof_conc = np.zeros(w, dtype=np.float32)
    top_h = min(90, h_act // 4)
    if top_h < 20 or w_act < 16:
        return False, ay0, ay0, prof_conc

    row_med = np.median(log_lum[ay0:ay0 + top_h, ax0:ax1], axis=1)
    min_r = 4 + int(np.argmin(row_med[4:top_h - 12]))
    min_val = float(row_med[min_r])
    rail_max = float(np.max(row_med[2:min_r]))
    wall_sub = log_lum[ay0 + top_h:ay1:max(1, h_act // 40), ax0:ax1:max(1, w_act // 40)]
    wall_med = float(np.median(wall_sub))

    if (wall_med - min_val) < 0.25 or (rail_max - min_val) < 0.25:
        return False, ay0, ay0, prof_conc

    y_crease = ay0 + min_r
    band_h = max(6, min(14, h_act // 45))
    y_end = min(ay1 - 16, y_crease + band_h)
    if y_end <= y_crease + 2:
        return False, ay0, ay0, prof_conc

    raw = np.median(log_lum[y_crease:y_end, ax0:ax1], axis=0).astype(np.float32)
    ker5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    sm = np.convolve(np.pad(raw, 2, mode="edge"), ker5, mode="valid")
    sm -= float(np.median(sm))
    if float(np.std(sm)) < 0.06:
        return False, ay0, ay0, prof_conc

    prof_conc[ax0:ax1] = sm
    return True, y_crease, y_end, prof_conc


def run(s2, n_bands=12):
    h, w = s2["height"], s2["width"]
    ax0, ay0, ax1, ay1 = s2.get("active_roi", (0, 0, w, h))
    log_lum = s2["log_lum"]
    gx_log = s2["gx_log"]
    weights = s2["weights"]

    has_conc, y_crease, y_wall_start, prof_top_conc = _detect_top_concavity(
        log_lum, ax0, ay0, ax1, ay1
    )
    h_act = ay1 - y_wall_start
    w_act = ax1 - ax0

    n_bands = max(4, min(n_bands, h_act // 8))
    edges_y = np.linspace(y_wall_start, ay1, n_bands + 1, dtype=int)

    if h_act <= 450 and w_act <= 180:
        band_lum_a = np.zeros((n_bands, w_act), dtype=np.float32)
        band_gx_a = np.zeros((n_bands, w_act), dtype=np.float32)
        band_trust_a = np.zeros((n_bands, w_act), dtype=np.float32)
        for b in range(n_bands):
            y0, y1 = edges_y[b], edges_y[b + 1]
            wb = weights[y0:y1, ax0:ax1]
            wb_col_mean = wb.mean(axis=0)
            lb = weighted_median_cols(log_lum[y0:y1, ax0:ax1], wb)
            lb_center = weighted_median_1d(lb, wb_col_mean)
            band_lum_a[b] = lb - lb_center
            band_gx_a[b] = weighted_median_cols(gx_log[y0:y1, ax0:ax1], wb)
            band_trust_a[b] = wb_col_mean
    else:
        # Fast 3-D batched band medians (~1.5 ms even at Full-HD 1080x1920!)
        sx = max(1, w_act // 180)
        min_bh = int(np.min(np.diff(edges_y)))
        sr = max(1, (min_bh + 19) // 20)
        n_r = max(4, min_bh // sr)
        r_offs = (np.arange(n_r) * sr)[None, :] + edges_y[:-1, None]  # shape (n_bands, n_r)
        w_3d = weights[r_offs, ax0:ax1:sx]
        l_3d = log_lum[r_offs, ax0:ax1:sx]
        g_3d = gx_log[r_offs, ax0:ax1:sx]

        band_trust_s = w_3d.mean(axis=1).astype(np.float32)
        band_lum_s = _weighted_median_3d(l_3d, w_3d)
        band_gx_s = _weighted_median_3d(g_3d, w_3d)
        for b in range(n_bands):
            band_lum_s[b] -= weighted_median_1d(band_lum_s[b], band_trust_s[b])

        if sx == 1:
            band_lum_a, band_gx_a, band_trust_a = band_lum_s, band_gx_s, band_trust_s
        else:
            band_lum_a = cv2.resize(band_lum_s, (w_act, n_bands), interpolation=cv2.INTER_LINEAR)
            band_gx_a = cv2.resize(band_gx_s, (w_act, n_bands), interpolation=cv2.INTER_LINEAR)
            band_trust_a = cv2.resize(band_trust_s, (w_act, n_bands), interpolation=cv2.INTER_LINEAR)

    # Initial unweighted median across bands to establish majority reference
    init_gx = np.median(band_gx_a, axis=0)
    gx_spread = max(float(np.median(np.abs(band_gx_a - init_gx[None, :]))) * 1.4826, 0.008)

    # Band consensus score: penalise bands whose gradient profile disagrees with majority
    band_err = np.median(np.abs(band_gx_a - init_gx[None, :]), axis=1)
    band_mean_trust = band_trust_a.mean(axis=1)
    band_consensus_w = np.exp(-0.5 * (band_err / (2.2 * gx_spread)) ** 2) * band_mean_trust
    band_consensus_w = np.maximum(band_consensus_w, 0.05).astype(np.float32)

    # Final fused 1-D profiles via weighted median across the bands
    # Keep per-band column trust floor tiny (0.005) so 2-3 clean bands easily outvote 9 letter bands!
    eff_band_w = band_consensus_w[:, None] * (np.maximum(band_trust_a, 0.005) ** 2)
    prof_lum_a = weighted_median_cols(band_lum_a, eff_band_w)
    prof_gx_a = weighted_median_cols(band_gx_a, eff_band_w)

    # Light 1-D smoothing (3-tap) to remove single-pixel quantisation jitter
    ker = np.array([0.25, 0.50, 0.25], dtype=np.float32)
    prof_lum_a = np.convolve(np.pad(prof_lum_a, 1, mode="edge"), ker, mode="valid")
    prof_gx_a = np.convolve(np.pad(prof_gx_a, 1, mode="edge"), ker, mode="valid")

    # Per-column band agreement [0..1]
    agree_mat = np.exp(-0.5 * ((band_gx_a - prof_gx_a[None, :]) / (2.0 * gx_spread)) ** 2)
    col_agree_a = np.average(agree_mat, axis=0, weights=band_consensus_w).astype(np.float32)

    # Scatter active-region profiles back into full-width arrays
    band_lum = np.zeros((n_bands, w), dtype=np.float32)
    band_gx = np.zeros((n_bands, w), dtype=np.float32)
    prof_lum = np.zeros(w, dtype=np.float32)
    prof_gx = np.zeros(w, dtype=np.float32)
    col_agreement = np.zeros(w, dtype=np.float32)
    band_lum[:, ax0:ax1] = band_lum_a
    band_gx[:, ax0:ax1] = band_gx_a
    prof_lum[ax0:ax1] = prof_lum_a
    prof_gx[ax0:ax1] = prof_gx_a
    col_agreement[ax0:ax1] = col_agree_a

    return {
        **s2,
        "n_bands": n_bands,
        "band_edges_y": edges_y,
        "band_lum": band_lum,
        "band_gx": band_gx,
        "band_consensus_w": band_consensus_w,
        "prof_lum": prof_lum,
        "prof_gx": prof_gx,
        "col_agreement": col_agreement,
        "has_top_concavity": has_conc,
        "top_conc_y": y_crease,
        "prof_top_conc": prof_top_conc,
    }


def render_debug(s3):
    h, w = s3["height"], s3["width"]
    disp_w = max(260, w * 3)
    sx = disp_w / w
    disp_h = min(420, max(200, int(round(h * min(sx, 1.5)))))

    img_vis = cv2.resize(s3["bgr"], (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    n_bands = s3["n_bands"]
    ey = np.linspace(0, disp_h, n_bands + 1, dtype=int)
    bw = s3["band_consensus_w"]
    bw_norm = bw / max(float(bw.max()), 1e-6)

    for b in range(n_bands):
        y0, y1 = ey[b], ey[b + 1]
        cv2.line(img_vis, (0, y1 - 1), (disp_w - 1, y1 - 1), (90, 90, 90), 1)
        col = (0, int(220 * bw_norm[b]), int(255 * (1.0 - bw_norm[b])))
        cv2.rectangle(img_vis, (0, y0 + 1), (6, y1 - 2), col, -1)
        cv2.putText(img_vis, f"b{b}:{bw[b]:.2f}", (9, (y0 + y1) // 2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)

    xs_disp = (np.arange(w, dtype=np.float32) + 0.5) * sx

    # Plot 1: All band_gx curves (grey) + fused prof_gx (cyan/red-blue)
    ph1 = 110
    p1 = np.full((ph1, disp_w, 3), 22, dtype=np.uint8)
    mid_y = ph1 // 2
    cv2.line(p1, (0, mid_y), (disp_w - 1, mid_y), (70, 70, 70), 1)
    gmax = max(float(np.max(np.abs(s3["band_gx"]))), 0.02)
    for b in range(n_bands):
        pts = np.column_stack([
            xs_disp.astype(np.int32),
            np.clip(mid_y - (s3["band_gx"][b] / gmax * (mid_y - 8)), 4, ph1 - 4).astype(np.int32),
        ])
        c_val = int(55 + 75 * bw_norm[b])
        cv2.polylines(p1, [pts], False, (c_val, c_val, c_val), 1, cv2.LINE_AA)

    pts_f = np.column_stack([
        xs_disp.astype(np.int32),
        np.clip(mid_y - (s3["prof_gx"] / gmax * (mid_y - 8)), 4, ph1 - 4).astype(np.int32),
    ])
    cv2.polylines(p1, [pts_f], False, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(p1, "Signed Gradient Profile: thin=12 bands, bold=consensus prof_gx",
                (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)

    # Plot 2: Fused relative log-luminance prof_lum
    ph2 = 95
    p2 = np.full((ph2, disp_w, 3), 26, dtype=np.uint8)
    lo_l, hi_l = float(s3["prof_lum"].min()), float(s3["prof_lum"].max())
    span_l = max(hi_l - lo_l, 0.05)
    pts_l = np.column_stack([
        xs_disp.astype(np.int32),
        np.clip(ph2 - 10 - ((s3["prof_lum"] - lo_l) / span_l * (ph2 - 24)), 6, ph2 - 6).astype(np.int32),
    ])
    cv2.polylines(p2, [pts_l], False, (120, 250, 140), 2, cv2.LINE_AA)
    cv2.putText(p2, f"Fused Log-Brightness Profile (mean band agreement={s3['col_agreement'].mean():.2f})",
                (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 220, 220), 1, cv2.LINE_AA)

    hdr = np.full((34, disp_w, 3), 20, dtype=np.uint8)
    cv2.putText(hdr, f"S3 Multi-Band Profile ({n_bands} bands + consensus voting)",
                (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
    return np.vstack([hdr, img_vis, p1, p2])
