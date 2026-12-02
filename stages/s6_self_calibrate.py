"""
Stage 6 — Self-Calibration (Face Widths + Lamp Lock) & Flat-Panel Detection
===========================================================================
1. Flat-Panel Check (`wall_mode` in {"CORRUGATED", "FLAT_PANEL"}):
   - Detects uncorrugated flat plates (e.g. front logo plates on 20ft containers)
     when rib gradient energy and vertical-band edge support are absent, avoiding
     hallucinated ribs.
2. Self-Calibrating Rib Proportions (per-face & per-container, NO per-type DB!):
   - Relaxes segment width bounds to physical safety limits [26 .. 128] mm so
     non-standard faces (like Front End Walls with ~105 mm wide Crests and ~34 mm
     steep Webs) snap directly onto their true bends.
   - Measures empirical widths of complete interior segments (B, D1, T, D2),
     normalises them to one 278 mm pitch, and re-decodes with the learned face
     proportions.
   - When a `session` dict is passed across frames of the same container face,
     locks the fixed lamp direction (`alpha`) and accumulates robust median widths
     across frames (eliminating single-frame logo-induced `alpha` flips!).
"""
import cv2
import numpy as np
from stages import CLASS_NAMES, CLASS_COLORS_BGR, PITCH_MM, NOMINAL_WIDTHS_MM
from stages import s5_decode


MIN_PART_SAFETY_MM = 26.0
MAX_PART_SAFETY_MM = 128.0


def create_session():
    """Mutable container-pass state shared across frames of one container face."""
    return {
        "alphas": [],
        "scales": [],
        "widths_mm": {0: [], 1: [], 2: [], 3: []},
        "locked_alpha_deg": None,
        "learned_widths_mm": list(NOMINAL_WIDTHS_MM),
        "frames_seen": 0,
    }


def _detect_flat_panel(s5):
    pg = s5["prof_gx"]
    pl = s5["prof_lum"]
    cands = s5["edge_candidates"]
    strong_vertical_edges = [c for c in cands if c["sign_support"] >= 0.62 and c["strength"] >= 0.015]
    p90_gx = float(np.percentile(np.abs(pg), 90))
    lum_span = float(np.percentile(pl, 95) - np.percentile(pl, 5))

    # Also check if horizontal ribs/swages dominate (e.g. front logo plates on 20ft containers!)
    h, w = s5["height"], s5["width"]
    m_x = max(2, int(0.10 * w))
    sy = max(1, h // 160)
    sx = max(1, w // 160)
    if w > 2 * m_x + 4:
        gx_in = np.abs(s5["gx_log"][::sy, m_x:w - m_x:sx])
        gy_in = np.abs(s5["gy_log"][::sy, m_x:w - m_x:sx])
    else:
        gx_in = np.abs(s5["gx_log"][::sy, ::sx])
        gy_in = np.abs(s5["gy_log"][::sy, ::sx])
    p90_gx_2d = max(float(np.percentile(gx_in, 90)), 1e-4)
    p90_gy_2d = float(np.percentile(gy_in, 90))
    # On any vertical-ribbed container wall, p90(|gx|) >> p90(|gy|) (ratio gy/gx ~ 0.15..0.65).
    # When gy dominates inside the interior (> 1.35x gx), it's a horizontal-swage or flat logo plate!
    horiz_dominated = p90_gy_2d > 1.35 * p90_gx_2d

    is_flat = (len(strong_vertical_edges) < 2 and p90_gx < 0.011 and lum_span < 0.09) or horiz_dominated
    return is_flat, {
        "strong_vertical_edges": len(strong_vertical_edges),
        "p90_abs_gx": round(p90_gx, 5),
        "p90_gy_over_gx": round(p90_gy_2d / p90_gx_2d, 2),
        "lum_span_log": round(lum_span, 4),
    }


def _lock_with_alpha_constraint(s5, target_alpha_deg, scale_mm_px):
    """Re-find best phase_mm when lamp hemisphere/angle is locked by the container session."""
    w_orig = s5["width"]
    pl = s5["prof_lum"]
    pg = s5["prof_gx"]
    ca = s5["col_agreement"]
    ds = max(1, int(round(w_orig / 72.0))) if w_orig > 85 else 1
    if ds > 1:
        w = w_orig // ds
        trim = w * ds
        pl = pl[:trim].reshape(w, ds).mean(axis=1)
        pg = pg[:trim].reshape(w, ds).mean(axis=1) * ds
        ca = ca[:trim].reshape(w, ds).mean(axis=1)
        scale_eff = scale_mm_px * ds
    else:
        w = w_orig
        scale_eff = scale_mm_px

    wt = np.clip(ca, 0.2, 1.0).astype(np.float32)
    wt /= wt.sum()

    pl_m = float(np.dot(wt, pl))
    pl_s = max(float(np.sqrt(np.dot(wt, (pl - pl_m) ** 2))), 0.03)
    obs_l = (((pl - pl_m) / pl_s) * wt).astype(np.float32)

    pg_m = float(np.dot(wt, pg))
    pg_s = max(float(np.sqrt(np.dot(wt, (pg - pg_m) ** 2))), 0.008)
    obs_g = (((pg - pg_m) / pg_s) * wt).astype(np.float32)

    alphas = np.array(s5_decode._ALPHAS_DEG)
    if abs(target_alpha_deg) <= 10.0:
        allowed = np.where(np.abs(alphas) <= 20.0)[0]
    elif target_alpha_deg < 0:
        allowed = np.where(alphas < -5.0)[0]
    else:
        allowed = np.where(alphas > 5.0)[0]

    phases = np.arange(0.0, PITCH_MM, 3.0 if w_orig > 85 else 2.0, dtype=np.float32)
    u_idx = np.floor((phases[:, None] + np.arange(w, dtype=np.float32)[None, :] * scale_eff) % PITCH_MM).astype(np.int32) % 278

    TL = np.take(s5_decode._LUM_TMPLS[allowed], u_idx, axis=1)
    TL_m = TL @ wt
    TL_s = np.maximum(np.sqrt(np.maximum(np.take(s5_decode._LUM_TMPLS2[allowed], u_idx, axis=1) @ wt - TL_m * TL_m, 1e-8)), 1e-4)
    corr_l = (TL @ obs_l) / TL_s

    TG = np.take(s5_decode._GX_TMPLS[allowed], u_idx, axis=1)
    TG_m = TG @ wt
    TG_s = np.maximum(np.sqrt(np.maximum(np.take(s5_decode._GX_TMPLS2[allowed], u_idx, axis=1) @ wt - TG_m * TG_m, 1e-8)), 1e-4)
    corr_g = (TG @ obs_g) / TG_s

    c_pen = 0.22 * np.abs(np.log(np.clip(pl_s, 0.04, 1.6) / np.clip(s5_decode._PHYS_STDS[allowed], 0.04, 1.6)))[:, None]
    sc = 0.54 * corr_l + 0.46 * corr_g - c_pen
    loc_a, p_idx = np.unravel_index(int(np.argmax(sc)), sc.shape)
    true_a_idx = int(allowed[loc_a])
    return float(phases[p_idx]), float(alphas[true_a_idx]), true_a_idx


def _flexible_viterbi_custom_widths(prof_lum, prof_gx, col_agree, mm_per_px,
                                    mu_lum, sig_lum, a_idx, widths_mm, phase_prior_mm,
                                    stiffness=0.22):
    """Contiguous-slice Semi-Markov Viterbi with custom per-class expected widths `widths_mm`
    and ~68-bin trellis downsampling on high-res cameras (~1 ms even at Full-HD!)."""
    w_orig = len(prof_lum)
    ds = max(1, int(round(w_orig / 68.0))) if w_orig > 80 else 1
    if ds > 1:
        w = w_orig // ds
        trim = w * ds
        prof_lum = prof_lum[:trim].reshape(w, ds).mean(axis=1)
        prof_gx = prof_gx[:trim].reshape(w, ds).mean(axis=1) * ds
        col_agree = col_agree[:trim].reshape(w, ds).mean(axis=1)
        mm_per_px = mm_per_px * ds
    else:
        w = w_orig

    l_nom = [wm / mm_per_px for wm in widths_mm]
    l_min = [max(3, int(np.floor(max(MIN_PART_SAFETY_MM, 0.52 * wm) / mm_per_px))) for wm in widths_mm]
    l_max = [max(l_min[c] + 2, int(np.ceil(min(MAX_PART_SAFETY_MM, 1.55 * widths_mm[c]) / mm_per_px))) for c in range(4)]

    abs_gx = np.abs(prof_gx)
    gx_ref = max(float(np.percentile(abs_gx, 88)), 0.012)

    col_cost = np.zeros((4, w), dtype=np.float64)
    for c in range(4):
        z = np.abs(prof_lum - mu_lum[c]) / sig_lum[c]
        huber = np.where(z <= 2.0, 0.5 * z * z, 2.0 * z - 2.0)
        flat_pen = (0.60 * (abs_gx / gx_ref) ** 2) if c in (0, 2) else 0.0
        col_cost[c] = (huber + flat_pen) * (0.4 + 0.6 * col_agree)

    pref = np.zeros((4, w + 1), dtype=np.float64)
    pref[:, 1:] = np.cumsum(col_cost, axis=1)

    gx_t = s5_decode._GX_TMPLS[a_idx]
    bnd_u = [0, 70, 138, 210]
    jump_expect = [float(np.mean(gx_t[np.arange(u0 - 3, u0 + 4) % 278])) for u0 in bnd_u]

    edge_mag_all = np.minimum(abs_gx / gx_ref, 2.8)
    bnd_cost_all = np.zeros((4, w + 1), dtype=np.float64)
    for c in range(4):
        j_exp = jump_expect[c]
        if abs(j_exp) > 0.22:
            bnd_cost_all[c, :w] = -1.15 * np.sign(prof_gx) * np.sign(j_exp) * edge_mag_all
        else:
            bnd_cost_all[c, :w] = -0.35 * np.minimum(abs_gx / gx_ref, 2.0)
        bnd_cost_all[c, w] = bnd_cost_all[c, w - 1]

    INF = 1e18
    cum_u = np.cumsum(widths_mm)
    end_u_nom = np.array([float(cum_u[0]), float(cum_u[1]), float(cum_u[2]), 0.0], dtype=np.float64)
    x_mm = np.arange(w + 1, dtype=np.float64) * mm_per_px
    u_all = (x_mm + phase_prior_mm) % PITCH_MM
    d_end = np.abs(u_all[None, :] - end_u_nom[:, None]) % PITCH_MM
    d_end = np.minimum(d_end, PITCH_MM - d_end)
    ph_pen_left = 0.25 * (d_end / 24.0) ** 2
    ph_pen_int = 0.18 * np.minimum(4.0, (d_end / 26.0) ** 2)

    b_idx = np.arange(w + 1)[:, None]
    a_idx_grid = np.arange(w + 1)[None, :]
    L_mat = b_idx - a_idx_grid

    seg_cost = np.full((4, w + 1, w + 1), INF, dtype=np.float64)
    for c in range(4):
        hi = l_max[c]
        lo = l_min[c]
        ln = l_nom[c]
        em_mat = pref[c, :, None] - pref[c, None, :]

        # 1) Left-border segments (a == 0, 1 <= b <= min(w, hi))
        b_hi = min(w, hi)
        bs = np.arange(1, b_hi + 1, dtype=np.float64)
        dur_l = np.where(bs > 1.10 * ln, 0.5 * ((bs - ln) / (stiffness * ln)) ** 2 * (0.5 * ln), 0.0)
        ph_l = ph_pen_left[c, 1:b_hi + 1].copy()
        if w <= hi:
            ph_l[-1] = 0.0
        seg_cost[c, 1:b_hi + 1, 0] = em_mat[1:b_hi + 1, 0] + dur_l + ph_l

        # 2) Interior segments (a >= 1, b < w, lo <= L <= hi)
        raw_d = 0.5 * ((np.maximum(L_mat, 0) - ln) / (stiffness * ln)) ** 2
        dur_int = np.minimum(4.5, raw_d) * (0.45 * ln)
        valid_int = (a_idx_grid >= 1) & (b_idx < w) & (L_mat >= lo) & (L_mat <= hi)
        tot_int = em_mat + dur_int + bnd_cost_all[c, None, :] + ph_pen_int[c, :, None]
        seg_cost[c] = np.where(valid_int, tot_int, seg_cost[c])

        # 3) Right-border segments (a >= 1, b == w, 1 <= L <= hi)
        a_r_min = max(1, w - hi)
        if a_r_min <= w - 1:
            Ls_r = (w - np.arange(a_r_min, w, dtype=np.float64))
            raw_r = 0.5 * ((Ls_r - ln) / (stiffness * ln)) ** 2
            dur_r = np.where(Ls_r <= 1.05 * ln, 0.0, np.minimum(4.5, raw_r) * (0.45 * ln))
            seg_cost[c, w, a_r_min:w] = em_mat[w, a_r_min:w] + dur_r + bnd_cost_all[c, a_r_min:w]

    dp = np.full((4, w + 1), INF, dtype=np.float64)
    dp[:, 0] = 0.0
    back_pos = np.full((4, w + 1), -1, dtype=np.int32)
    prev_idx = np.array([3, 0, 1, 2])
    c_idx = np.arange(4)

    for b in range(1, w + 1):
        tot = dp[prev_idx, :b] + seg_cost[:, b, :b]
        ai = tot.argmin(axis=1)
        dp[:, b] = tot[c_idx, ai]
        back_pos[:, b] = ai

    best_c = int(dp[:, w].argmin())
    segments = []
    cur_b, cur_c = w, best_c
    while cur_b > 0:
        a = max(0, int(back_pos[cur_c, cur_b]))
        s_px = a * ds
        e_px = w_orig if cur_b == w else cur_b * ds
        segments.append({"start_px": s_px, "end_px": e_px, "class_id": cur_c, "class_name": CLASS_NAMES[cur_c]})
        cur_b = a
        cur_c = (cur_c - 1) & 3
    segments.reverse()

    labels = np.zeros(w_orig, dtype=np.uint8)
    for seg in segments:
        labels[seg["start_px"]:seg["end_px"]] = seg["class_id"]
    return labels, segments


def run(s5, session=None):
    w = s5["width"]
    pl = s5["prof_lum"]
    pg = s5["prof_gx"]
    col_agree = s5["col_agreement"]

    is_flat, flat_info = _detect_flat_panel(s5)
    if is_flat:
        return {
            **s5,
            "wall_mode": "FLAT_PANEL",
            "flat_panel_info": flat_info,
            "decoded_edges": [],
            "learned_widths_mm": list(NOMINAL_WIDTHS_MM),
            "width_anomalies": [],
            "alpha_locked_by_session": False,
        }

    scale = s5["decoded_scale_mm_px"]
    est_alpha = s5["estimated_light_alpha_deg"]
    phase_mm = s5["decoded_phase_mm"]
    a_idx = int(np.argmin(np.abs(np.array(s5_decode._ALPHAS_DEG) - est_alpha)))
    alpha_locked = False

    # 1. If a container session exists and has >=3 confident frames, enforce lamp-side lock!
    if session is not None and session.get("locked_alpha_deg") is not None:
        lock_a = session["locked_alpha_deg"]
        # Re-lock if sign flipped on an isolated noisy/logo frame
        if (abs(lock_a) > 12.0 and est_alpha * lock_a < 0) or abs(est_alpha - lock_a) > 35.0:
            phase_mm, est_alpha, a_idx = _lock_with_alpha_constraint(s5, lock_a, scale)
            alpha_locked = True
        if len(session["scales"]) >= 3:
            med_s = float(np.median(session["scales"]))
            scale = float(np.clip(0.5 * scale + 0.5 * med_s, 0.92 * med_s, 1.08 * med_s))

    base_widths = list(session["learned_widths_mm"]) if session is not None else list(NOMINAL_WIDTHS_MM)

    # 2. Relaxed-width pass (stiffness=0.28) so wide Front-Wall Crests / steep Webs snap to real edges
    prior_mu, obs_std = s5_decode._class_priors_from_template(pl, a_idx)
    mu_lum, sig_lum = s5_decode._estimate_class_params(pl, pg, s5["decoded_labels"], prior_mu, obs_std)
    labels_1, segs_1 = _flexible_viterbi_custom_widths(
        pl, pg, col_agree, scale, mu_lum, sig_lum, a_idx, base_widths, phase_mm, stiffness=0.28
    )

    # 3. Learn empirical face widths from complete interior segments (frame + session)
    frame_obs_w = {0: [], 1: [], 2: [], 3: []}
    for seg in segs_1[1:-1]:
        w_mm = (seg["end_px"] - seg["start_px"]) * scale
        if MIN_PART_SAFETY_MM <= w_mm <= MAX_PART_SAFETY_MM:
            frame_obs_w[seg["class_id"]].append(w_mm)

    if session is not None:
        session["frames_seen"] += 1
        if s5["decode_confidence"] >= 0.30 and not alpha_locked:
            session["alphas"].append(est_alpha)
            session["scales"].append(scale)
            if len(session["alphas"]) >= 3:
                session["locked_alpha_deg"] = float(np.median(session["alphas"]))
        for c in range(4):
            if s5["decode_confidence"] >= 0.28 and frame_obs_w[c]:
                session["widths_mm"][c].extend(frame_obs_w[c])

    learned_w = list(base_widths)
    for c in range(4):
        pool = (session["widths_mm"][c] if (session is not None and len(session["widths_mm"][c]) >= 2)
                else frame_obs_w[c])
        if pool:
            learned_w[c] = float(np.median(pool))
    # Symmetrise webs slightly if only one web was observed completely in a single frame
    if session is None:
        if frame_obs_w[1] and not frame_obs_w[3]:
            learned_w[3] = learned_w[1]
        elif frame_obs_w[3] and not frame_obs_w[1]:
            learned_w[1] = learned_w[3]

    # Normalise learned widths so full cycle = 278 mm within safety limits
    learned_w = [float(np.clip(x, MIN_PART_SAFETY_MM, MAX_PART_SAFETY_MM)) for x in learned_w]
    norm_factor = PITCH_MM / max(sum(learned_w), 1e-6)
    learned_w = [round(float(np.clip(x * norm_factor, MIN_PART_SAFETY_MM, MAX_PART_SAFETY_MM)), 1) for x in learned_w]
    if session is not None:
        session["learned_widths_mm"] = learned_w

    # 4. Final decode using the self-calibrated face widths & updated class emissions
    mu_lum2, sig_lum2 = s5_decode._estimate_class_params(pl, pg, labels_1, prior_mu, obs_std)
    labels, segments = _flexible_viterbi_custom_widths(
        pl, pg, col_agree, scale, mu_lum2, sig_lum2, a_idx, learned_w, phase_mm, stiffness=0.18
    )

    # Check local width anomalies against this container's OWN learned widths (dent cue!)
    width_anomalies = []
    for i, seg in enumerate(segments):
        seg["width_px"] = seg["end_px"] - seg["start_px"]
        seg["width_mm"] = round(seg["width_px"] * scale, 1)
        seg["is_partial"] = (i == 0) or (i == len(segments) - 1)
        exp_w = learned_w[seg["class_id"]]
        seg["expected_width_mm"] = exp_w
        dev_pct = 100.0 * (seg["width_mm"] - exp_w) / max(exp_w, 1.0)
        seg["width_dev_pct"] = round(dev_pct, 1) if not seg["is_partial"] else 0.0
        if (not seg["is_partial"]) and abs(dev_pct) >= 18.0:
            width_anomalies.append({
                "segment_idx": i,
                "class_name": seg["class_name"],
                "start_px": seg["start_px"],
                "end_px": seg["end_px"],
                "width_mm": seg["width_mm"],
                "expected_mm": exp_w,
                "dev_pct": round(dev_pct, 1),
            })

    decoded_edges = []
    for i in range(len(segments) - 1):
        left_seg, right_seg = segments[i], segments[i + 1]
        xb = right_seg["start_px"]
        x_sub, g_val = s5_decode._refine_boundary_subpx(pg, xb)
        decoded_edges.append({
            "x_px": xb,
            "x_subpx": x_sub,
            "polarity": +1 if g_val >= 0 else -1,
            "grad_val": round(g_val, 5),
            "class_left": left_seg["class_name"],
            "class_right": right_seg["class_name"],
        })

    return {
        **s5,
        "wall_mode": "CORRUGATED",
        "flat_panel_info": flat_info,
        "decoded_labels": labels,
        "decoded_segments": segments,
        "decoded_edges": decoded_edges,
        "decoded_scale_mm_px": round(scale, 4),
        "estimated_light_alpha_deg": est_alpha,
        "learned_widths_mm": learned_w,
        "width_anomalies": width_anomalies,
        "alpha_locked_by_session": alpha_locked,
        "class_means_log": {CLASS_NAMES[c]: round(float(mu_lum2[c]), 3) for c in range(4)},
    }


def render_debug(s6, gt_labels=None):
    h, w = s6["height"], s6["width"]
    disp_w = max(300, w * 4)
    sx = disp_w / w
    disp_h = min(420, max(200, int(round(h * min(sx, 1.4)))))
    orig_vis = cv2.resize(s6["bgr"], (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    if s6["wall_mode"] == "FLAT_PANEL":
        hdr = np.full((48, disp_w, 3), 30, dtype=np.uint8)
        cv2.putText(hdr, "S6 Self-Calibrate: FLAT_PANEL detected (uncorrugated wall plate)",
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(hdr, f"info: {s6['flat_panel_info']}",
                    (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 200, 200), 1, cv2.LINE_AA)
        return np.vstack([hdr, orig_vis])

    lbl = s6["decoded_labels"]
    lbl_disp = cv2.resize(lbl[None, :], (disp_w, 1), interpolation=cv2.INTER_NEAREST)[0]
    tint = np.zeros((disp_h, disp_w, 3), dtype=np.uint8)
    for cid, col in CLASS_COLORS_BGR.items():
        tint[:, lbl_disp == cid] = col
    overlay = cv2.addWeighted(orig_vis, 0.62, tint, 0.38, 0)

    for e in s6["decoded_edges"]:
        xd = int(round((e["x_subpx"] + 0.5) * sx))
        cv2.line(overlay, (xd, 0), (xd, disp_h - 1), (255, 255, 255), 2, cv2.LINE_AA)

    for seg in s6["decoded_segments"]:
        xc = int(round(0.5 * (seg["start_px"] + seg["end_px"]) * sx))
        tag = seg["class_name"] + ("*" if seg["is_partial"] else "")
        tcol = (0, 230, 255) if abs(seg.get("width_dev_pct", 0.0)) >= 18.0 else (255, 255, 255)
        cv2.putText(overlay, tag, (max(2, xc - 11), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.putText(overlay, tag, (max(2, xc - 11), 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, tcol, 1, cv2.LINE_AA)
        cv2.putText(overlay, f"{seg['width_mm']:.0f}", (max(2, xc - 12), 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, tcol, 1, cv2.LINE_AA)

    lw = s6["learned_widths_mm"]
    hdr = np.full((48, disp_w, 3), 22, dtype=np.uint8)
    cv2.putText(hdr, f"S6 Self-Calib ({s6['wall_mode']}): learned B/D1/T/D2 = {lw[0]:.0f}/{lw[1]:.0f}/{lw[2]:.0f}/{lw[3]:.0f} mm",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
    lock_txt = "LOCKED" if s6["alpha_locked_by_session"] else "frame"
    cv2.putText(hdr, f"alpha={s6['estimated_light_alpha_deg']:+.0f}d ({lock_txt})  width_anomalies={len(s6['width_anomalies'])}",
                (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (175, 220, 250), 1, cv2.LINE_AA)
    return np.vstack([hdr, overlay])
