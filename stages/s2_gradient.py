"""
Stage 2 — Signed Log-Domain Horizontal Gradient
===============================================
Computes the SIGNED horizontal derivative d(log I)/dx WITHOUT taking abs()!
- Positive (+gx, shown in RED):  dark -> bright transition going left-to-right
- Negative (-gx, shown in BLUE): bright -> dark transition going left-to-right

Why log-domain + anisotropic vertical smoothing:
- Inside uniform stickers or faded paint, log(Albedo) is constant so d(log Albedo)/dx = 0;
  only the underlying geometric corrugation shading slope survives!
- Vertical smoothing (sigma_y > sigma_x) suppresses pixel shot noise along the
  vertical ribs without blurring horizontal edge positions.
"""
import cv2
import numpy as np


def run(s1, sigma_x=1.0, sigma_y=3.0):
    log_lum = s1["log_lum"]

    # Anisotropic Gaussian: gentle in X (preserve sub-pixel edge position), stronger in Y (rib axis)
    smooth = cv2.GaussianBlur(log_lum, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)

    # Signed Sobel-X/Y with fused scale=0.125 inside OpenCV C++ SIMD (zero extra copy!)
    gx_log = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)
    gy_log = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)

    if s1.get("is_padded", False):
        h, w = s1["height"], s1["width"]
        ax0, ay0, ax1, ay1 = s1.get("active_roi", (0, 0, w, h))
        pad_l = min(ax1 - 2, ax0 + 2) if ax0 > 0 else ax0
        pad_r = max(pad_l + 2, ax1 - 2) if ax1 < w else ax1
        if ay0 > 0:
            gx_log[:ay0, :] = 0.0
            gy_log[:ay0, :] = 0.0
        if ay1 < h:
            gx_log[ay1:, :] = 0.0
            gy_log[ay1:, :] = 0.0
        if pad_l > 0:
            gx_log[:, :pad_l] = 0.0
            gy_log[:, :pad_l] = 0.0
        if pad_r < w:
            gx_log[:, pad_r:] = 0.0
            gy_log[:, pad_r:] = 0.0

    return {
        **s1,
        "gx_log": gx_log,
        "gy_log": gy_log,
    }


def render_debug(s2):
    h, w = s2["height"], s2["width"]
    gx = s2["gx_log"]
    scale = max(float(np.percentile(np.abs(gx), 98)), 0.02)
    norm = np.clip(gx / scale, -1.0, 1.0)

    # Diverging Blue (-) / Dark-Grey (0) / Red (+) map
    grad_vis = np.full((h, w, 3), 30, dtype=np.uint8)
    pos = np.clip(norm, 0.0, 1.0)
    neg = np.clip(-norm, 0.0, 1.0)
    # Red for +gx (dark -> bright), Blue-Cyan for -gx (bright -> dark)
    grad_vis[:, :, 2] = np.clip(30 + 225 * pos, 0, 255).astype(np.uint8)
    grad_vis[:, :, 1] = np.clip(30 + 90 * pos + 110 * neg, 0, 255).astype(np.uint8)
    grad_vis[:, :, 0] = np.clip(30 + 225 * neg, 0, 255).astype(np.uint8)

    # Weighted gradient (gx * soft_weight) showing how letter strokes get suppressed
    w_gx = norm * s2["weights"]
    w_vis = np.full((h, w, 3), 30, dtype=np.uint8)
    w_vis[:, :, 2] = np.clip(30 + 225 * np.clip(w_gx, 0.0, 1.0), 0, 255).astype(np.uint8)
    w_vis[:, :, 1] = np.clip(30 + 90 * np.clip(w_gx, 0.0, 1.0) + 110 * np.clip(-w_gx, 0.0, 1.0), 0, 255).astype(np.uint8)
    w_vis[:, :, 0] = np.clip(30 + 225 * np.clip(-w_gx, 0.0, 1.0), 0, 255).astype(np.uint8)

    sep = np.full((h, 4, 3), 60, dtype=np.uint8)
    body = np.hstack([s2["bgr"], sep, grad_vis, sep, w_vis])
    bw = max(body.shape[1], 340)
    canvas = np.full((h + 44, bw, 3), 24, dtype=np.uint8)
    canvas[44:, :body.shape[1]] = body
    cv2.putText(canvas, "S2 Signed Gradient: Orig | Raw d(logI)/dx | Weighted d(logI)/dx",
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "RED = (+) dark->bright    BLUE = (-) bright->dark   (sign preserved!)",
                (6, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (170, 215, 250), 1, cv2.LINE_AA)
    return canvas
