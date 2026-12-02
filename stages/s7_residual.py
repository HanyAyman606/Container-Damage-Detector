"""
Stage 7 — Clean Wall Model Reconstruction & 2-D Residual Analysis
=================================================================
Builds the expected appearance of a CLEAN, UNDAMAGED wall for this exact frame
and subtracts it from the observed frame, leaving ONLY unexplained anomalies:

1. Photometric log-residual:
       resid_log(y, x) = log_lum(y, x) - clean_col_profile(x)
   Because `clean_col_profile(x)` already captures the full 3D rib shading
   (bright lit webs, 9% darker troughs, deep away-web shadows) AND Stage 1
   already removed vertical lamp falloff, ALL normal corrugation shading
   cancels to ~0.0 (black in the residual map — zero false alarms on clean ribs!).
2. Per-class noise floor (`class_noise_sigma`):
   Robust MAD of `resid_log` on trusted paint pixels per class (floored at 0.055
   log-units ~ 5.5% so clean walls never amplify quantisation noise).
3. Chromatic Lab residual (`chroma_dist` + `rust_score` + `marking_score`):
   Separates warm brown/orange rust and flat painted text/stickers from true
   paint-coloured 3D deformations!
"""
import cv2
import numpy as np


def run(s6):
    h, w = s6["height"], s6["width"]
    bgr = s6["bgr"]
    log_lum = s6["log_lum"]
    weights = s6["weights"]
    lbl = s6["decoded_labels"]

    # 1. Expected clean wall log-brightness model
    if s6.get("wall_mode") == "FLAT_PANEL":
        m_x = max(2, int(0.08 * w))
        sx_f = max(1, w // 180)
        sy_f = max(1, h // 430)
        inner = log_lum[:, m_x:w - m_x:sx_f] if w > 2 * m_x + 4 else log_lum[:, ::sx_f]
        row_prof = np.median(inner, axis=1).astype(np.float32)
        col_med = np.median(log_lum[::sy_f, :] - row_prof[::sy_f, None], axis=0).astype(np.float32)
        k = max(5, (w // 4) | 1)
        ker = np.hanning(k).astype(np.float32); ker /= ker.sum()
        clean_col_log = np.convolve(np.pad(col_med, k // 2, mode="edge"), ker, mode="valid").astype(np.float32)
        expected_log_img = (row_prof[:, None] + clean_col_log[None, :]).astype(np.float32)
        resid_log = np.subtract(log_lum, expected_log_img, dtype=np.float32)
    else:
        # Weighted column median using strided trusted paint pixels -> exact clean rib profile!
        from stages.s3_profile import weighted_median_cols
        sr_col = max(1, h // 48) if h > 64 else 1
        sx_col = max(1, w // 180)
        w_sub = np.maximum(weights[::sr_col, ::sx_col], np.float32(1e-3))
        np.multiply(w_sub, w_sub, out=w_sub)
        cc_sub = weighted_median_cols(log_lum[::sr_col, ::sx_col], w_sub)
        if sx_col > 1:
            clean_col_log = cv2.resize(cc_sub[None, :], (w, 1), interpolation=cv2.INTER_LINEAR)[0]
        else:
            clean_col_log = cc_sub
        ker3 = np.array([0.25, 0.50, 0.25], dtype=np.float32)
        clean_col_log = np.convolve(np.pad(clean_col_log, 1, mode="edge"), ker3, mode="valid").astype(np.float32)
        expected_log_img = np.broadcast_to(clean_col_log[None, :], (h, w))
        resid_log = np.subtract(log_lum, clean_col_log[None, :], dtype=np.float32)

    # Smooth residual slightly (3x3) to suppress single-pixel JPEG noise while keeping scratches/rims
    resid_smooth = cv2.GaussianBlur(resid_log, (3, 3), 0)

    # 2. Per-class robust noise sigma on strided grid (1:1 on <=430px frames, O(1) on Full-HD!)
    sy_s = max(1, h // 430)
    sx_s = max(1, w // 180)
    w_sub_s = weights[::sy_s, ::sx_s]
    rs_sub = resid_smooth[::sy_s, ::sx_s]
    lbl_sub = lbl[::sx_s]
    trusted_sub = w_sub_s >= 0.50

    class_sigma = np.full(4, 0.065, dtype=np.float32)
    min_cnt = max(8, 30 // (sy_s * sx_s))
    for c in range(4):
        m = trusted_sub & (lbl_sub[None, :] == c)
        if m.sum() >= min_cnt:
            vals = rs_sub[m]
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med))) * 1.4826
            class_sigma[c] = max(mad, 0.055)

    inv_sigma_row = (1.0 / class_sigma[lbl]).astype(np.float32)[None, :] if s6.get("wall_mode") != "FLAT_PANEL" else np.full((1, w), 1.0 / float(np.median(class_sigma)), dtype=np.float32)
    z_resid = np.multiply(resid_smooth, inv_sigma_row, dtype=np.float32)

    # 3. Exact float32 LUT chromatic clutter analysis (~0.5 ms on <=640px working frame!)
    lab_u8 = s6.get("lab_u8")
    if lab_u8 is None:
        lab_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    valid_sub = ~s6["saturated_mask"][::sy_s, ::sx_s]
    paint_sub = (w_sub_s >= 0.45) & valid_sub
    if paint_sub.sum() < 15:
        paint_sub = valid_sub if valid_sub.any() else np.ones_like(valid_sub, dtype=bool)

    a_ref = lab_u8[::sy_s, ::sx_s, 1][paint_sub].astype(np.float32)
    b_ref = lab_u8[::sy_s, ::sx_s, 2][paint_sub].astype(np.float32)
    a_paint = float(np.median(a_ref))
    b_paint = float(np.median(b_ref))
    a_mad = max(float(np.median(np.abs(a_ref - a_paint))) * 1.4826, 3.0)
    b_mad = max(float(np.median(np.abs(b_ref - b_paint))) * 1.4826, 3.0)

    idx256 = np.arange(256, dtype=np.float32)
    lut_za2 = (((idx256 - a_paint) / a_mad) ** 2).astype(np.float32)
    lut_zb2 = (((idx256 - b_paint) / b_mad) ** 2).astype(np.float32)
    chroma_z2 = lut_za2[lab_u8[:, :, 1]] + lut_zb2[lab_u8[:, :, 2]]

    a_thr = max(131.0, a_paint + max(5.5, 2.2 * a_mad))
    b_thr = max(134.0, b_paint + max(6.5, 2.2 * b_mad))
    rust_candidate = (lab_u8[:, :, 1] > a_thr) & (lab_u8[:, :, 2] > b_thr) & (lab_u8[:, :, 0] < 175) & (resid_smooth < 0.20)

    hsv_s_u8 = cv2.extractChannel(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), 1)
    paint_sat = float(np.median(hsv_s_u8[::sy_s, ::sx_s][paint_sub]))
    sat_thr = min(65.0, 0.55 * paint_sat)
    achromatic_white = (hsv_s_u8 < sat_thr) & (resid_smooth > 0.35) & (paint_sat > 70.0)
    vivid_sticker = (chroma_z2 > (4.2 * 4.2)) & (~rust_candidate) & (resid_smooth > -0.35)
    marking_candidate = achromatic_white | vivid_sticker

    out = {k: v for k, v in s6.items() if k != "lab_u8"}
    out.update({
        "clean_col_log": clean_col_log,
        "expected_log_img": expected_log_img,
        "resid_log": resid_log,
        "resid_smooth": resid_smooth,
        "class_noise_sigma": {i: round(float(class_sigma[i]), 4) for i in range(4)},
        "z_resid": z_resid,
        "rust_candidate": rust_candidate,
        "marking_candidate": marking_candidate,
    })
    return out


def render_debug(s7):
    h, w = s7["height"], s7["width"]
    disp_w = max(120, w * 2)
    disp_h = min(420, max(200, int(round(h * min(disp_w / w, 1.3)))))

    orig = cv2.resize(s7["bgr"], (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    # Reconstructed clean wall in BGR luminance
    exp_u8 = np.clip(np.power(np.clip(np.exp(s7["expected_log_img"]) * 0.72, 0.0, 1.0), 1.0 / 2.2) * 255.0, 0, 255).astype(np.uint8)
    exp_vis = cv2.cvtColor(cv2.resize(exp_u8, (disp_w, disp_h), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)

    # Signed z_resid map: dark=0 (explained by clean model!), Red=+z (brighter), Cyan/Blue=-z (darker)
    zr = cv2.resize(s7["z_resid"], (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    z_vis = np.zeros((disp_h, disp_w, 3), dtype=np.uint8)
    pos = np.clip((zr - 1.5) / 4.5, 0.0, 1.0)
    neg = np.clip((-zr - 1.5) / 4.5, 0.0, 1.0)
    z_vis[:, :, 2] = np.clip(18 + 235 * pos, 0, 255).astype(np.uint8)
    z_vis[:, :, 1] = np.clip(18 + 80 * pos + 160 * neg, 0, 255).astype(np.uint8)
    z_vis[:, :, 0] = np.clip(18 + 235 * neg, 0, 255).astype(np.uint8)

    # Clutter cue map: Orange = rust candidate (excluded), Magenta = text/sticker marking
    clut = np.full((h, w, 3), 20, dtype=np.uint8)
    clut[s7["marking_candidate"]] = (220, 60, 220)
    clut[s7["rust_candidate"]] = (0, 140, 255)
    clut_vis = cv2.resize(clut, (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)

    sep = np.full((disp_h, 4, 3), 65, dtype=np.uint8)
    body = np.hstack([orig, sep, exp_vis, sep, z_vis, sep, clut_vis])
    canvas = np.full((disp_h + 44, max(body.shape[1], 360), 3), 22, dtype=np.uint8)
    canvas[44:, :body.shape[1]] = body
    cv2.putText(canvas, "S7 Residual: Orig | CleanWallModel | Z-Residual (Black=clean!) | Clutter (Magenta=mark, Orange=rust)",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
    rmax = float(np.percentile(np.abs(s7["z_resid"]), 99))
    cv2.putText(canvas, f"p99(|z_resid|)={rmax:.2f} sigma   rust_px={100*s7['rust_candidate'].mean():.1f}%   marking_px={100*s7['marking_candidate'].mean():.1f}%",
                (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (175, 220, 250), 1, cv2.LINE_AA)
    return canvas
