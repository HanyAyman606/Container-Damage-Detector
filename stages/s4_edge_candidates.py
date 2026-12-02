"""
Stage 4 — Signed Sub-Pixel Vertical Edge Candidates
===================================================
Extracts signed local extrema (+1 dark->bright, -1 bright->dark) from the
consensus gradient profile `prof_gx` with parabolic sub-pixel refinement,
and measures vertical band sign agreement for each candidate.

Debug output also runs the legacy `EdgeDetector` side-by-side to show what
keeping the gradient sign + multi-band voting fixes.
"""
import cv2
import numpy as np
from core.edge_detector import EdgeDetector


def _parabolic_peak(y_m1, y_0, y_p1):
    denom = y_m1 - 2.0 * y_0 + y_p1
    if abs(denom) < 1e-9:
        return 0.0, float(y_0)
    delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))
    peak_val = float(y_0 - 0.25 * (y_m1 - y_p1) * delta)
    return delta, peak_val


def run(s3, min_sep_mm=22.0):
    w = s3["width"]
    ax0, _, ax1, _ = s3.get("active_roi", (0, 0, w, s3["height"]))
    pg = s3["prof_gx"]
    pg_act = pg[ax0:ax1]
    band_gx = s3["band_gx"]
    bw = s3["band_consensus_w"]
    mm_per_px = s3["mm_per_px"] or 4.5

    # Adaptive noise floor from robust MAD of active prof_gx
    med_g = float(np.median(pg_act))
    mad_g = max(float(np.median(np.abs(pg_act - med_g))) * 1.4826, 0.005)
    p90_abs = float(np.percentile(np.abs(pg_act), 90))
    thresh = max(1.35 * mad_g, 0.22 * p90_abs, 0.008)

    min_sep_px = max(3, int(round(min_sep_mm / mm_per_px)))

    raw = []
    for x in range(max(1, ax0 + 1), min(w - 1, ax1 - 1)):
        val = pg[x]
        if val >= thresh and val >= pg[x - 1] and val >= pg[x + 1]:
            dx, pk = _parabolic_peak(pg[x - 1], pg[x], pg[x + 1])
            sign_sup = float(np.average((band_gx[:, x] > 0).astype(np.float32), weights=bw))
            raw.append({
                "x_int": x,
                "x_subpx": round(x + dx, 3),
                "polarity": +1,
                "strength": round(abs(pk), 5),
                "sign_support": round(sign_sup, 3),
            })
        elif val <= -thresh and val <= pg[x - 1] and val <= pg[x + 1]:
            dx, pk = _parabolic_peak(-pg[x - 1], -pg[x], -pg[x + 1])
            sign_sup = float(np.average((band_gx[:, x] < 0).astype(np.float32), weights=bw))
            raw.append({
                "x_int": x,
                "x_subpx": round(x + dx, 3),
                "polarity": -1,
                "strength": round(abs(pk), 5),
                "sign_support": round(sign_sup, 3),
            })

    # Non-maximum suppression among same-polarity candidates closer than min_sep_px
    candidates = []
    for c in sorted(raw, key=lambda d: d["strength"] * (0.5 + 0.5 * d["sign_support"]), reverse=True):
        conflict = any(
            (k["polarity"] == c["polarity"] and abs(k["x_subpx"] - c["x_subpx"]) < min_sep_px)
            or abs(k["x_subpx"] - c["x_subpx"]) < max(2.0, 0.5 * min_sep_px)
            for k in candidates
        )
        if not conflict:
            candidates.append(c)
    candidates.sort(key=lambda d: d["x_subpx"])

    return {
        **s3,
        "edge_thresh": thresh,
        "edge_candidates": candidates,
    }


def render_debug(s4):
    h, w = s4["height"], s4["width"]
    disp_w = max(220, w * 3)
    sx = disp_w / w
    disp_h = min(400, max(180, int(round(h * min(sx, 1.4)))))

    # Left: legacy EdgeDetector
    old_ed = EdgeDetector()
    old_ed.image = s4["bgr"].copy()
    _, _, _, old_centers = old_ed._preprocess_vertical_edges()
    left_vis = cv2.resize(s4["bgr"], (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    for xc in old_centers:
        xd = int(round((xc + 0.5) * sx))
        cv2.line(left_vis, (xd, 0), (xd, disp_h - 1), (0, 255, 255), 2)

    # Right: new signed sub-pixel candidates (+1 Red, -1 Cyan/Blue)
    right_vis = cv2.resize(s4["bgr"], (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    for c in s4["edge_candidates"]:
        xd = int(round((c["x_subpx"] + 0.5) * sx))
        col = (50, 60, 255) if c["polarity"] > 0 else (255, 190, 30)
        thick = 2 if c["sign_support"] >= 0.65 else 1
        cv2.line(right_vis, (xd, 0), (xd, disp_h - 1), col, thick, cv2.LINE_AA)
        tag = "+" if c["polarity"] > 0 else "-"
        cv2.putText(right_vis, f"{tag}{c['sign_support']:.1f}", (max(1, xd - 12), 16 + (c["x_int"] % 3) * 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, col, 1, cv2.LINE_AA)

    sep = np.full((disp_h, 6, 3), 65, dtype=np.uint8)
    body = np.hstack([left_vis, sep, right_vis])
    canvas = np.full((disp_h + 44, body.shape[1], 3), 22, dtype=np.uint8)
    canvas[44:, :] = body
    cv2.putText(canvas, f"S4 Edges: Old EdgeDetector ({len(old_centers)})  vs  New Signed Sub-px ({len(s4['edge_candidates'])})",
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Right panel: RED (+) dark->bright,  BLUE (-) bright->dark,  number = band sign support",
                (6, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (175, 215, 250), 1, cv2.LINE_AA)
    return canvas
