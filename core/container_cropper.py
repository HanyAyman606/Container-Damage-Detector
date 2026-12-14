"""
Pre-S0 Stage: Apparent Container Cropper
========================================
Isolates and crops the primary apparent corrugated container from a scene
(e.g. a truck carrying a container) while masking out the truck cab,
background stacked containers, sky, road, and chassis before Stage 0.
"""
import os
import cv2
import numpy as np


def _fill_interior_holes(mask_u8):
    """Fill enclosed holes inside a binary uint8 mask (values 0/1)."""
    h, w = mask_u8.shape
    flood = (mask_u8 > 0).astype(np.uint8) * 255
    ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    # Pad by 1px background so border-touching foreground doesn't block floodFill
    padded = cv2.copyMakeBorder(flood, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff_pad = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_pad, (0, 0), 128)
    filled = (padded[1:-1, 1:-1] != 128).astype(np.uint8)
    return filled


def _isolate_front_face(crop_bgr, crop_m):
    """
    If both a front face and an oblique side face are present in the mask,
    detect the 3D corner post (y_top slope change + Lab brightness jump) and
    keep only the flatter front-facing panel, excluding occluded/background edges.
    """
    ch, cw = crop_m.shape
    if cw < 80 or ch < 40:
        return crop_m

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    y_top = np.full(cw, np.nan, dtype=np.float32)
    col_L = np.full(cw, np.nan, dtype=np.float32)
    col_h = np.zeros(cw, dtype=np.float32)

    for x in range(cw):
        ys = np.where(crop_m[:, x])[0]
        if len(ys) > 10:
            y_top[x] = float(ys[0])
            col_L[x] = float(np.median(lab[ys, x, 0]))
            col_h[x] = float(ys[-1] - ys[0])

    max_h = float(col_h.max())
    if max_h < 20:
        return crop_m
    full_cols = col_h > 0.65 * max_h

    win = max(35, cw // 8)
    margin = max(win, int(0.12 * cw))
    if cw <= 2 * margin:
        return crop_m

    scores = np.zeros(cw, dtype=np.float32)
    slope_chg = np.zeros(cw, dtype=np.float32)
    L_jmp = np.zeros(cw, dtype=np.float32)

    for x in range(margin, cw - margin):
        if not full_cols[x]:
            continue
        xl = np.arange(x - win, x)
        xr = np.arange(x, x + win)
        vl = (~np.isnan(y_top[xl])) & full_cols[xl]
        vr = (~np.isnan(y_top[xr])) & full_cols[xr]
        if vl.sum() < 20 or vr.sum() < 20:
            continue
        stl = float(np.polyfit(xl[vl], y_top[xl][vl], 1)[0])
        str_ = float(np.polyfit(xr[vr], y_top[xr][vr], 1)[0])
        sc = abs(str_ - stl)
        lj = abs(float(np.mean(col_L[xr][vr]) - np.mean(col_L[xl][vl])))
        slope_chg[x] = sc
        L_jmp[x] = lj
        scores[x] = sc * (1.0 + lj / 15.0)

    bx = int(np.argmax(scores))
    out_m = crop_m.copy()
    if slope_chg[bx] >= 0.25 and L_jmp[bx] >= 12.0:
        xl_all = np.where(full_cols[:bx])[0]
        xr_all = bx + np.where(full_cols[bx:])[0]
        sl_all = abs(float(np.polyfit(xl_all, y_top[xl_all], 1)[0])) if len(xl_all) > 15 else 999.0
        sr_all = abs(float(np.polyfit(xr_all, y_top[xr_all], 1)[0])) if len(xr_all) > 15 else 999.0
        if sl_all <= sr_all:
            out_m[:, bx:] = False
        else:
            out_m[:, :bx] = False

    # Drop occluded/background fringe columns whose smoothed Lab color diverges from the full-height face core
    full_mask = out_m & full_cols[None, :]
    if np.any(full_mask):
        face_lab = np.median(lab[full_mask], axis=0)
        col_dist = np.zeros(cw, dtype=np.float32)
        has_col = np.zeros(cw, dtype=bool)
        for x in range(cw):
            ys = np.where(out_m[:, x])[0]
            if len(ys) > 0:
                col_med = np.median(lab[ys, x], axis=0)
                dL = col_med[0] - face_lab[0]
                da = col_med[1] - face_lab[1]
                db = col_med[2] - face_lab[2]
                col_dist[x] = float(np.sqrt(0.25 * dL * dL + da * da + db * db))
                has_col[x] = True
        # Smooth across rib peaks/valleys so a single bright rib doesn't sever a valid wing
        k_w = max(5, cw // 20) | 1
        col_dist_s = cv2.GaussianBlur(col_dist.reshape(1, -1), (k_w, 1), 0).ravel()
        for x in range(cw):
            if not full_cols[x] and has_col[x] and col_dist_s[x] >= 22.0:
                out_m[:, x] = False
        num, labels, stats, _ = cv2.connectedComponentsWithStats(out_m.astype(np.uint8))
        if num > 1:
            best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            out_m = labels == best

    # Fill any internal holes or edge bays so all cropping stays strictly at the outer boundary
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    out_u8 = cv2.morphologyEx(out_m.astype(np.uint8), cv2.MORPH_CLOSE, k_close)
    out_b = out_u8 > 0
    for x in range(cw):
        ys = np.where(out_b[:, x])[0]
        if len(ys) > 1:
            out_b[ys[0] : ys[-1] + 1, x] = True
    for y in range(ch):
        xs = np.where(out_b[y, :])[0]
        if len(xs) > 1:
            out_b[y, xs[0] : xs[-1] + 1] = True

    return out_b


def crop_apparent_container(image_or_path, max_work_dim=640, pad_px=4):
    """
    Detect the apparent corrugated container and mask out the cab/background.

    Parameters
    ----------
    image_or_path : str or np.ndarray
        Path to input image or BGR uint8 image array.
    max_work_dim : int
        Working resolution max dimension for fast segmentation.
    pad_px : int
        Optional pixel padding around the detected bounding box.

    Returns
    -------
    dict
        Keys: 'cropped_bgr', 'mask_full', 'bbox', 'original_shape', 'crop_shape'.
    """
    if isinstance(image_or_path, str):
        bgr = cv2.imread(image_or_path)
        if bgr is None:
            raise FileNotFoundError(f"Cannot read image: {image_or_path}")
    else:
        bgr = image_or_path

    H, W = bgr.shape[:2]
    sf = float(max_work_dim) / float(max(H, W)) if max(H, W) > max_work_dim else 1.0
    sw = max(32, int(round(W * sf)))
    sh = max(32, int(round(H * sf)))
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if sf < 1.0 else bgr.copy()

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    # Alternating vertical-rib corrugation score (requires both +gx and -gx locally)
    gx_pos = np.tanh(np.maximum(0.0, gx - 0.7 * gy) / 40.0)
    gx_neg = np.tanh(np.maximum(0.0, -gx - 0.7 * gy) / 40.0)
    w_win = max(15, sw // 16) | 1
    h_win = max(25, sh // 6) | 1
    corrug = np.minimum(
        cv2.boxFilter(gx_pos, -1, (w_win, h_win)),
        cv2.boxFilter(gx_neg, -1, (w_win, h_win)),
    )
    cmax = float(corrug.max()) + 1e-6

    # Pick dominant corrugated container core (downweight extreme top/bottom borders)
    seed_map = corrug.copy()
    seed_map[: int(0.08 * sh), :] *= 0.25
    seed_map[int(0.88 * sh) :, :] *= 0.25
    seed_bin = (seed_map > 0.35 * float(seed_map.max() + 1e-6)).astype(np.uint8)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(seed_bin)
    if num <= 1:
        # Fallback: return uncropped copy if no corrugated structure is found
        mask_full = np.full((H, W), 255, dtype=np.uint8)
        return {
            "cropped_bgr": bgr.copy(),
            "mask_full": mask_full,
            "bbox": (0, 0, W, H),
            "original_shape": (H, W),
            "crop_shape": (H, W),
        }

    best_lbl = max(range(1, num), key=lambda i: float(seed_map[labels == i].sum()))
    core = labels == best_lbl
    med_lab = np.median(lab[core], axis=0)

    dL = np.abs(lab[:, :, 0] - med_lab[0])
    da = lab[:, :, 1] - med_lab[1]
    db = lab[:, :, 2] - med_lab[2]
    color_dist = np.sqrt(0.35 * dL * dL + da * da + db * db)

    # GrabCut initialization: separates container paint/ribs from cab & background
    gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[color_dist > 38.0] = cv2.GC_BGD
    gc_mask[(corrug < 0.10 * cmax) & (color_dist > 22.0)] = cv2.GC_BGD
    gc_mask[color_dist <= 26.0] = cv2.GC_PR_FGD
    gc_mask[core & (color_dist < 20.0)] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    if np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD):
        cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        fg = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
    else:
        fg = (color_dist <= 28.0).astype(np.uint8)

    # Break bridges across strong horizontal container rails / gaps (separates stacked containers)
    h_barrier = ((gy > 45.0) & (gy > 1.3 * np.abs(gx))).astype(np.uint8)
    h_barrier = cv2.dilate(h_barrier, np.ones((3, 15), np.uint8))
    fg_cut = fg.copy()
    fg_cut[h_barrier > 0] = 0

    num2, labels2, _, _ = cv2.connectedComponentsWithStats(fg_cut)
    if num2 > 1:
        best2 = max(range(1, num2), key=lambda i: int(np.sum((labels2 == i) & core)))
        mask_small = cv2.dilate((labels2 == best2).astype(np.uint8), np.ones((5, 5), np.uint8)) & fg
    else:
        mask_small = fg

    # Fill interior holes (logos, watermarks, dents) so S1..S9 see a solid container face
    mask_small = _fill_interior_holes(mask_small)

    # Map mask to full resolution and extract tight bounding box
    mask_full = cv2.resize(mask_small * 255, (W, H), interpolation=cv2.INTER_NEAREST)
    ys, xs = np.where(mask_full > 0)
    if len(xs) == 0 or len(ys) == 0:
        mask_full = np.full((H, W), 255, dtype=np.uint8)
        return {
            "cropped_bgr": bgr.copy(),
            "mask_full": mask_full,
            "bbox": (0, 0, W, H),
            "original_shape": (H, W),
            "crop_shape": (H, W),
        }

    x0 = max(0, int(xs.min()))
    y0 = max(0, int(ys.min()))
    x1 = min(W, int(xs.max()) + 1)
    y1 = min(H, int(ys.max()) + 1)

    # Isolate the flatter front face if both front & side faces are visible
    front_m = _isolate_front_face(bgr[y0:y1, x0:x1], mask_full[y0:y1, x0:x1] > 0)
    mask_full.fill(0)
    mask_full[y0:y1, x0:x1] = front_m.astype(np.uint8) * 255

    ys, xs = np.where(mask_full > 0)
    x0 = max(0, int(xs.min()) - pad_px)
    y0 = max(0, int(ys.min()) - pad_px)
    x1 = min(W, int(xs.max()) + 1 + pad_px)
    y1 = min(H, int(ys.max()) + 1 + pad_px)

    masked_full = cv2.bitwise_and(bgr, bgr, mask=mask_full)
    cropped_bgr = masked_full[y0:y1, x0:x1].copy()

    return {
        "cropped_bgr": cropped_bgr,
        "mask_full": mask_full,
        "bbox": (x0, y0, x1, y1),
        "original_shape": (H, W),
        "crop_shape": cropped_bgr.shape[:2],
    }


def render_debug(original_bgr, result):
    """Create a side-by-side visualization of the Pre-S0 container crop."""
    H, W = original_bgr.shape[:2]
    disp_h = 400
    scale_orig = disp_h / float(H)
    orig_w = max(120, int(round(W * scale_orig)))

    overlay = original_bgr.copy()
    mask_bool = result["mask_full"] > 0
    overlay[mask_bool] = (
        0.70 * overlay[mask_bool].astype(np.float32) + 0.30 * np.array([0, 220, 80], dtype=np.float32)
    ).astype(np.uint8)
    x0, y0, x1, y1 = result["bbox"]
    cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (255, 160, 0), 3)
    left = cv2.resize(overlay, (orig_w, disp_h), interpolation=cv2.INTER_AREA)

    crop = result["cropped_bgr"]
    ch, cw = crop.shape[:2]
    scale_crop = disp_h / float(max(1, ch))
    crop_w = max(120, int(round(cw * scale_crop)))
    right = cv2.resize(crop, (crop_w, disp_h), interpolation=cv2.INTER_AREA)

    sep = np.full((disp_h, 6, 3), 65, dtype=np.uint8)
    body = np.hstack([left, sep, right])
    canvas = np.full((disp_h + 44, body.shape[1], 3), 22, dtype=np.uint8)
    canvas[44:, :] = body
    cv2.putText(
        canvas,
        f"Pre-S0 Apparent Container Crop: orig={W}x{H} -> crop={cw}x{ch} (bbox={x0},{y0},{x1},{y1})",
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Left: green mask + bbox (cab & background ignored)  |  Right: cropped input fed to S0..S9",
        (8, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (170, 220, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas
