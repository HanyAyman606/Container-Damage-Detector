"""
Stage 1 — Pre-processing, Log-Normalisation & Soft Pixel Trust Weights
======================================================================
High-throughput SIMD/LUT implementation:
1. Hard exclusion (weight = 0) ONLY for objective saturation / dead pixels.
2. Fast uint8 CIE Lab conversion (cached for Stage 7!) + strided robust MAD
   for O(1) statistical estimation without multi-megabyte boolean-index copies.
3. Smooth 2nd-order vertical illumination trend on colour-trusted paint blocks.
4. Log-luminance + soft trust weights in [0.005, 1.0].
"""
import cv2
import numpy as np


def _robust_mad_2d(arr, mask=None):
    """Subsample in 2-D BEFORE boolean indexing to avoid multi-MB temporary copies."""
    h, w = arr.shape[:2]
    sy = max(1, h // 160)
    sx = max(1, w // 160)
    sub = arr[::sy, ::sx]
    if mask is not None:
        msub = mask[::sy, ::sx]
        vals = sub[msub] if np.any(msub) else sub.ravel()
    else:
        vals = sub.ravel()
    vals_f = vals.astype(np.float32, copy=False)
    med = float(np.median(vals_f))
    mad = float(np.median(np.abs(vals_f - med))) * 1.4826
    return med, max(mad, 1e-4)


def run(s0, flat_field=None, sat_thresh=252):
    bgr = s0["bgr"]
    lum_lin = s0["lum_lin"]
    h, w = s0["height"], s0["width"]

    # 1. Objective hard exclusion: clipped/saturated pixels + padded borders
    max_ch = np.maximum(np.maximum(bgr[:, :, 0], bgr[:, :, 1]), bgr[:, :, 2])
    saturated_mask = max_ch >= sat_thresh
    valid_mask = ~saturated_mask
    ax0, ay0, ax1, ay1 = s0.get("active_roi", (0, 0, w, h))
    is_padded = s0.get("is_padded", False)
    if is_padded:
        if ay0 > 0:
            valid_mask[:ay0, :] = False
        if ay1 < h:
            valid_mask[ay1:, :] = False
        if ax0 > 0:
            valid_mask[:, :ax0] = False
        if ax1 < w:
            valid_mask[:, ax1:] = False

    # 2. Fast uint8 CIE Lab (OpenCV AVX2 ~0.9 ms at HD; cached for Stage 7!)
    lab_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    a_med, a_mad = _robust_mad_2d(lab_u8[:, :, 1], valid_mask)
    b_med, b_mad = _robust_mad_2d(lab_u8[:, :, 2], valid_mask)
    inv_cscale = 1.0 / max(float(np.hypot(a_mad, b_mad)), 3.5)

    # Evaluate smooth soft pixel weights on an adaptive working grid (1:1 for <=650px!)
    pw = 1 if max(h, w) <= 650 else 2
    lab_w = lab_u8 if pw == 1 else lab_u8[::pw, ::pw]
    lum_w = lum_lin if pw == 1 else lum_lin[::pw, ::pw]
    val_w = valid_mask if pw == 1 else valid_mask[::pw, ::pw]

    # Exact float32 1-D LUT indexing (~0.3 ms on <=640px working frame; 100% bit-exact!)
    idx256 = np.arange(256, dtype=np.float32)
    lut_da2 = (((idx256 - a_med) * inv_cscale) ** 2 * (1.0 / (2.2 * 2.2))).astype(np.float32)
    lut_db2 = (((idx256 - b_med) * inv_cscale) ** 2 * (1.0 / (2.2 * 2.2))).astype(np.float32)
    d2_chroma = lut_da2[lab_w[:, :, 1]] + lut_db2[lab_w[:, :, 2]]
    w_color_w = (1.0 / (1.0 + d2_chroma * d2_chroma)).astype(np.float32)

    # 3. Smooth quadratic vertical lamp-falloff fit on strided paint blocks
    if flat_field is not None and flat_field.shape == (h, w):
        lum_corr = lum_lin / np.maximum(flat_field, 0.05)
        row_trend = np.median(flat_field, axis=1)
    else:
        hw_g, ww_g = lum_w.shape
        sx_b = max(1, ww_g // 96)
        lum_s = lum_w[:, ::sx_b]
        paint_s = (w_color_w[:, ::sx_b] >= 0.50) & val_w[:, ::sx_b]
        global_med_lum, _ = _robust_mad_2d(lum_w, val_w)

        n_blk = min(24, max(8, hw_g // 16))
        blk_edges = np.linspace(0, hw_g, n_blk + 1, dtype=int)
        blk_y, blk_v = [], []
        for bi in range(n_blk):
            r0, r1 = blk_edges[bi], blk_edges[bi + 1]
            sr = max(1, (r1 - r0) // 16)
            mb = paint_s[r0:r1:sr]
            if mb.sum() >= max(6, mb.size // 6):
                blk_y.append(0.5 * (r0 + r1 - 1) * pw)
                blk_v.append(float(np.median(lum_s[r0:r1:sr][mb])))
        if len(blk_y) >= 5:
            ys_all = (np.arange(h, dtype=np.float32) / max(h - 1, 1)) * 2.0 - 1.0
            yb_norm = (np.array(blk_y, dtype=np.float32) / max(h - 1, 1)) * 2.0 - 1.0
            coeffs = np.polyfit(yb_norm, np.array(blk_v, dtype=np.float32), deg=2)
            row_trend = np.polyval(coeffs, ys_all).astype(np.float32)
            row_trend = np.clip(row_trend, 0.35 * global_med_lum, 2.20 * global_med_lum)
        else:
            row_trend = np.full(h, max(global_med_lum, 1e-4), dtype=np.float32)
        ref_level = max(float(np.median(row_trend)), 1e-4)
        inv_row = (1.0 / np.maximum(row_trend / ref_level, 0.20)).astype(np.float32)
        lum_corr = np.multiply(lum_lin, inv_row[:, None])

    # Strided 90th-percentile of colour-trusted paint
    hw_g, ww_g = w_color_w.shape
    sy_w, sx_w = max(1, hw_g // 160), max(1, ww_g // 160)
    lc_sub = lum_corr[::pw * sy_w, ::pw * sx_w]
    pv_sub = (w_color_w[::sy_w, ::sx_w] >= 0.50) & val_w[::sy_w, ::sx_w]
    v_sub = lc_sub[pv_sub] if pv_sub.sum() >= 20 else lc_sub.ravel()
    p90 = max(float(np.percentile(v_sub, 90)), 1e-4)
    lum_ratio = np.multiply(lum_corr, np.float32(1.0 / p90), out=lum_corr)
    log_lum = cv2.log(np.clip(lum_ratio, np.float32(1e-3), np.float32(10.0)))

    # 4. Remaining soft pixel trust cues [0.005 .. 1.0] evaluated on working grid
    log_w = log_lum if pw == 1 else log_lum[::pw, ::pw]
    ll_sub = log_w[::sy_w, ::sx_w]
    ll_ref = ll_sub[pv_sub] if pv_sub.sum() >= 20 else ll_sub.ravel()
    l_med = float(np.median(ll_ref))
    l_mad = max(float(np.median(np.abs(ll_ref - l_med))) * 1.4826, 0.18)
    d_l = np.maximum(np.float32(0.0), np.abs(log_w - np.float32(l_med)) * np.float32(1.0 / l_mad) - np.float32(2.2))
    w_luma_w = np.float32(1.0) / (np.float32(1.0) + d_l * d_l * d_l)

    k_blur_y = 5 if pw == 1 else 3
    log_blur = cv2.GaussianBlur(log_w, (3, k_blur_y), 0)
    gy_w = np.abs(cv2.Sobel(log_blur, cv2.CV_32F, 0, 1, ksize=3, scale=0.125))
    _, gy_mad = _robust_mad_2d(gy_w, val_w)
    d_gy = gy_w * np.float32(1.0 / (3.0 * max(gy_mad, 0.025)))
    w_vert_w = np.float32(1.0) / (np.float32(1.0) + d_gy * d_gy)

    weights_w = np.clip(w_color_w * w_luma_w * w_vert_w, np.float32(0.005), np.float32(1.0)).astype(np.float32)
    if pw == 1:
        weights = weights_w
    else:
        weights = cv2.resize(weights_w, (w, h), interpolation=cv2.INTER_LINEAR)
    weights[saturated_mask] = 0.0
    if is_padded:
        if ay0 > 0:
            weights[:ay0, :] = 0.0
        if ay1 < h:
            weights[ay1:, :] = 0.0
        if ax0 > 0:
            weights[:, :ax0] = 0.0
        if ax1 < w:
            weights[:, ax1:] = 0.0

    return {
        **s0,
        "lab_u8": lab_u8,
        "saturated_mask": saturated_mask,
        "saturated_pct": 100.0 * float(cv2.countNonZero(saturated_mask.view(np.uint8))) / float(h * w),
        "row_trend": row_trend,
        "lum_ratio": lum_ratio,
        "log_lum": log_lum,
        "weights": weights,
    }


def render_debug(s1):
    h, w = s1["height"], s1["width"]
    orig = s1["bgr"]
    norm_u8 = np.clip(np.power(np.clip(s1["lum_ratio"] * 0.75, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
    norm_bgr = cv2.cvtColor(norm_u8, cv2.COLOR_GRAY2BGR)
    w_u8 = np.clip(s1["weights"] * 255.0, 0, 255).astype(np.uint8)
    w_heat = cv2.applyColorMap(w_u8, cv2.COLORMAP_INFERNO)
    w_heat[s1["saturated_mask"]] = (0, 255, 255)
    sep = np.full((h, 4, 3), 60, dtype=np.uint8)
    body = np.hstack([orig, sep, norm_bgr, sep, w_heat])
    bw = max(body.shape[1], 320)
    canvas = np.full((h + 44, bw, 3), 24, dtype=np.uint8)
    canvas[44:, :body.shape[1]] = body
    cv2.putText(canvas, f"S1 Preprocess: Orig | NormRatio | SoftWeights (mean={s1['weights'].mean():.2f})",
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Saturated={s1['saturated_pct']:.2f}%  (Yellow=trusted paint, Purple=text/sticker/dent)",
                (6, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 215, 250), 1, cv2.LINE_AA)
    return canvas
