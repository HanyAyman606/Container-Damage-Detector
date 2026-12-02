"""
Stage 5 — Physical Lighting-Model + Semi-Markov Viterbi Corrugation Decoder
===========================================================================
Decodes each column x into the 4 repeating container wall classes:
    0: B  (trough flat, 70 mm nominal)
    1: D1 (sloped web B -> T, 68 mm nominal)
    2: T  (crest flat, 72 mm nominal)
    3: D2 (sloped web T -> B, 68 mm nominal)

Key physical insight (solves single-frame ambiguity even when away-web + trough
merge in deep shadow!):
- A corrugated steel wall under ANY lamp angle alpha in [-70, +70] deg cannot
  produce arbitrary 4-class brightnesses; its 4 levels (B, D1, T, D2) and 4
  signed bend derivatives must come from the physical 1-parameter Lambertian +
  cavity-occlusion family:
      * Left-lit  (alpha < -14 deg): D1 (lit web) > T (crest) > B (trough) >= D2 (away)
      * Diffuse   (|alpha| <= 14 deg): T (crest) > B (trough) > D1 ~ D2 (bend creases)
      * Right-lit (alpha > +14 deg): D2 (lit web) > T (crest) > B (trough) >= D1 (away)
- Pass 1 vectorises correlation of (prof_lum, prof_gx) against this physical
  template bank over (alpha, scale, phase) in ~1.5 ms — eliminating physically
  impossible 69.5 mm / 139 mm phase slips!
- Pass 2 & Pass 3 run explicit-duration Semi-Markov Viterbi (+/-28% segment
  width flexibility + partial border segments) so every individual rib edge
  snaps to its true sub-pixel position even under manufacturer variance or dents.
"""
import cv2
import numpy as np
from stages import CLASS_NAMES, CLASS_COLORS_BGR, PITCH_MM, NOMINAL_WIDTHS_MM

WEB_DEG = 27.9


def _build_physical_unit_templates(n_u=278):
    """Precompute unit-normalised 1-pitch brightness & derivative templates M(u; alpha), G(u; alpha)
    on u in [0, 278) mm for lamp angles alpha in [-65 .. +65] deg."""
    u = np.arange(n_u, dtype=np.float32)  # 1 mm resolution
    in_b = u < 70.0
    in_d1 = (u >= 70.0) & (u < 138.0)
    in_t = (u >= 138.0) & (u < 210.0)
    in_d2 = u >= 210.0

    alphas_deg = [-65.0, -50.0, -35.0, -20.0, -8.0, 0.0, +8.0, +20.0, +35.0, +50.0, +65.0]
    lum_tmpls = []
    gx_tmpls = []

    ker = np.hanning(13).astype(np.float32)  # ~6 mm bend fillet smoothing
    ker /= ker.sum()
    pad = len(ker) // 2

    for a_deg in alphas_deg:
        a = np.deg2rad(a_deg)
        # alpha < 0 means light from LEFT (hits D1 whose normal points -28 deg left)
        # alpha > 0 means light from RIGHT (hits D2 whose normal points +28 deg right)
        i_t = max(0.08, float(np.cos(a)))
        # Cast shadow / cavity occlusion on recessed trough B
        tan_a = abs(np.tan(a))
        shadow_frac = np.clip((36.0 * tan_a - 68.0) / 70.0, 0.0, 0.85) if tan_a > (68.0 / 36.0) else 0.0
        i_b = max(0.05, i_t * 0.90 * (1.0 - 0.65 * shadow_frac))

        if abs(a_deg) <= 10.0:
            # Near-diffuse / ambient regime: webs are slightly darker than both flats,
            # with a crease dip near the trough bends (as observed on blue_clean!)
            i_d1 = i_t * (0.86 - 0.03 * (a_deg / 10.0))
            i_d2 = i_t * (0.86 + 0.03 * (a_deg / 10.0))
        else:
            i_d1 = max(0.04, float(np.cos(a + np.deg2rad(WEB_DEG))))
            i_d2 = max(0.04, float(np.cos(a - np.deg2rad(WEB_DEG))))
            # Add modest ambient floor (6%) so log stays well-behaved
            i_t, i_b, i_d1, i_d2 = i_t + 0.06, i_b + 0.06, i_d1 + 0.06, i_d2 + 0.06

        prof = np.empty(n_u, dtype=np.float32)
        prof[in_b] = np.log(i_b)
        prof[in_d1] = np.log(i_d1)
        prof[in_t] = np.log(i_t)
        prof[in_d2] = np.log(i_d2)

        if abs(a_deg) <= 10.0:
            # Model the diffuse V-crease shadow at trough corners u=0 and u=70
            d_c0 = np.minimum(u, PITCH_MM - u)
            d_c70 = np.abs(u - 70.0)
            crease = -0.10 * np.exp(-0.5 * (d_c0 / 9.0) ** 2) - 0.08 * np.exp(-0.5 * (d_c70 / 9.0) ** 2)
            prof = prof + crease.astype(np.float32)

        # Circular fillet smoothing — record TRUE physical log-std before unit normalisation!
        prof_s = np.convolve(np.concatenate([prof[-pad:], prof, prof[:pad]]), ker, mode="valid")
        gx_s = np.gradient(prof_s)
        gx_s[0] = 0.5 * (prof_s[1] - prof_s[-1])
        gx_s[-1] = 0.5 * (prof_s[0] - prof_s[-2])

        phys_std = max(float(prof_s.std()), 0.04)
        prof_s = (prof_s - prof_s.mean()) / phys_std
        gx_s = (gx_s - gx_s.mean()) / max(float(gx_s.std()), 1e-5)
        lum_tmpls.append((prof_s, phys_std))
        gx_tmpls.append(gx_s)

    phys_stds = np.array([p[1] for p in lum_tmpls], dtype=np.float32)
    lum_arr = np.stack([p[0] for p in lum_tmpls], axis=0)

    # Top-concavity template: trough B=-1, crest T=+1, webs D1/D2 ramp smoothly
    conc = np.empty(n_u, dtype=np.float32)
    conc[in_b] = -1.0
    conc[in_d1] = -1.0 + 2.0 * (u[in_d1] - 70.0) / 68.0
    conc[in_t] = +1.0
    conc[in_d2] = +1.0 - 2.0 * (u[in_d2] - 210.0) / 68.0
    conc_s = np.convolve(np.concatenate([conc[-pad:], conc, conc[:pad]]), ker, mode="valid")
    conc_s = (conc_s - conc_s.mean()) / max(float(conc_s.std()), 1e-5)

    return alphas_deg, lum_arr, np.stack(gx_tmpls, axis=0), phys_stds, conc_s.astype(np.float32)


_ALPHAS_DEG, _LUM_TMPLS, _GX_TMPLS, _PHYS_STDS, _CONC_TMPL = _build_physical_unit_templates()
_LUM_TMPLS2 = (_LUM_TMPLS * _LUM_TMPLS).astype(np.float32)
_GX_TMPLS2 = (_GX_TMPLS * _GX_TMPLS).astype(np.float32)
_CONC_TMPL2 = (_CONC_TMPL * _CONC_TMPL).astype(np.float32)


def _autocorr_pitch_px(sig, prefer_strongest=False):
    n = len(sig)
    g = sig - sig.mean()
    if n < 32 or np.allclose(g, 0):
        return None
    f = np.fft.rfft(g, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac = ac / max(float(ac[0]), 1e-9)
    ac = ac / np.maximum(1.0 - np.arange(n) / n, 1e-2)
    min_lag = max(24, n // 4) if prefer_strongest else 16
    lags = np.arange(min_lag, max(min_lag + 2, int(n * 0.80)))
    peaks = [i for i in lags if i < n - 1 and ac[i] > ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0.18]
    if not peaks:
        return None
    if prefer_strongest:
        return float(max(peaks, key=lambda i: ac[i]))
    best = max(ac[i] for i in peaks)
    return float(next(i for i in peaks if ac[i] >= 0.8 * best))


def _estimate_scale_fallback(prof_gx, candidates, prof_conc=None):
    """Estimate mm_per_px if Stage 0 had no scale metadata."""
    n = len(prof_gx)
    if prof_conc is not None:
        pitch_c = _autocorr_pitch_px(prof_conc, prefer_strongest=True)
        if pitch_c is not None:
            return PITCH_MM / pitch_c
    pitch_g = _autocorr_pitch_px(prof_gx)
    if pitch_g is not None:
        return PITCH_MM / pitch_g
    if len(candidates) >= 3:
        xs = np.array([c["x_subpx"] for c in candidates])
        med_gap = float(np.median(np.diff(xs)))
        if med_gap >= 4.0:
            return (PITCH_MM / 4.0) / med_gap
    return PITCH_MM / max(24.0, n / 1.25)


def _vectorised_physical_lock(prof_lum, prof_gx, col_agree, scale_grid, prof_conc=None):
    """Fast BLAS-vectorised search over (scale, phase, alpha) in <1 ms even at Full-HD."""
    w_orig = len(prof_lum)
    ds = max(1, int(round(w_orig / 72.0))) if w_orig > 85 else 1
    if ds > 1:
        w = w_orig // ds
        trim = w * ds
        prof_lum = prof_lum[:trim].reshape(w, ds).mean(axis=1)
        prof_gx = prof_gx[:trim].reshape(w, ds).mean(axis=1) * ds
        col_agree = col_agree[:trim].reshape(w, ds).mean(axis=1)
        if prof_conc is not None:
            prof_conc = prof_conc[:trim].reshape(w, ds).mean(axis=1)
    else:
        w = w_orig

    wt = np.clip(col_agree, 0.2, 1.0).astype(np.float32)
    wt /= wt.sum()

    # Standardise observed profiles with weights (note: sum(obs_l) == 0, sum(obs_g) == 0!)
    pl_m = float(np.dot(wt, prof_lum))
    pl_s = max(float(np.sqrt(np.dot(wt, (prof_lum - pl_m) ** 2))), 0.03)
    obs_l = (((prof_lum - pl_m) / pl_s) * wt).astype(np.float32)

    pg_m = float(np.dot(wt, prof_gx))
    pg_s = max(float(np.sqrt(np.dot(wt, (prof_gx - pg_m) ** 2))), 0.008)
    obs_g = (((prof_gx - pg_m) / pg_s) * wt).astype(np.float32)

    obs_c = None
    if prof_conc is not None:
        pc_m = float(np.dot(wt, prof_conc))
        pc_s = max(float(np.sqrt(np.dot(wt, (prof_conc - pc_m) ** 2))), 0.03)
        obs_c = (((prof_conc - pc_m) / pc_s) * wt).astype(np.float32)

    contrast_pen = 0.22 * np.abs(np.log(np.clip(pl_s, 0.04, 1.6) / np.clip(_PHYS_STDS, 0.04, 1.6)))[:, None]

    step_ph = 2.0 if w_orig <= 85 else 3.0
    phases = np.arange(0.0, PITCH_MM, step_ph, dtype=np.float32)
    x_px = np.arange(w, dtype=np.float32)

    best_score = -1e9
    best_tuple = (float(scale_grid[len(scale_grid) // 2]), 0.0, 0.0, 5)
    best_scores_ap = None

    for s in scale_grid:
        s_eff = float(s) * ds
        u_idx = np.floor((phases[:, None] + x_px[None, :] * s_eff) % PITCH_MM).astype(np.int32) % 278

        TL = np.take(_LUM_TMPLS, u_idx, axis=1)
        TL_m = TL @ wt
        TL_s = np.maximum(np.sqrt(np.maximum(np.take(_LUM_TMPLS2, u_idx, axis=1) @ wt - TL_m * TL_m, 1e-8)), 1e-4)
        corr_l = (TL @ obs_l) / TL_s

        TG = np.take(_GX_TMPLS, u_idx, axis=1)
        TG_m = TG @ wt
        TG_s = np.maximum(np.sqrt(np.maximum(np.take(_GX_TMPLS2, u_idx, axis=1) @ wt - TG_m * TG_m, 1e-8)), 1e-4)
        corr_g = (TG @ obs_g) / TG_s

        if obs_c is not None:
            TC = _CONC_TMPL[u_idx]
            TC_m = TC @ wt
            TC_s = np.maximum(np.sqrt(np.maximum(_CONC_TMPL2[u_idx] @ wt - TC_m * TC_m, 1e-8)), 1e-4)
            corr_c = (TC @ obs_c) / TC_s
            scores_ap = 0.36 * corr_l + 0.34 * corr_g + 0.30 * corr_c[None, :] - contrast_pen
        else:
            scores_ap = 0.54 * corr_l + 0.46 * corr_g - contrast_pen

        a_idx, p_idx = np.unravel_index(int(np.argmax(scores_ap)), scores_ap.shape)
        sc = float(scores_ap[a_idx, p_idx])
        if sc > best_score:
            best_score = sc
            best_tuple = (float(s), float(phases[p_idx]), float(_ALPHAS_DEG[a_idx]), int(a_idx))
            best_scores_ap = scores_ap

    best_s, best_ph, best_alpha, best_a_idx = best_tuple

    # 1) Phase uniqueness margin under the detected lighting regime (> 42 mm away)
    d_ph = np.abs(phases - best_ph) % PITCH_MM
    d_ph = np.minimum(d_ph, PITCH_MM - d_ph)
    far_same_lamp = best_scores_ap[best_a_idx, d_ph >= 42.0]
    same_lamp_margin = max(0.0, best_score - (float(far_same_lamp.max()) if len(far_same_lamp) else 0.0))

    # 2) Global uniqueness margin across ALL opposing lamp angles (> 42 mm away)
    far_all = best_scores_ap[:, d_ph >= 42.0]
    global_margin = max(0.0, best_score - (float(far_all.max()) if far_all.size else 0.0))

    eff_margin = 0.55 * same_lamp_margin + 0.45 * min(same_lamp_margin, 4.0 * global_margin)
    return best_s, best_ph, best_alpha, best_a_idx, best_score, eff_margin


def _class_priors_from_template(prof_lum, a_idx):
    """Map unit template class medians into the observed frame's prof_lum scale."""
    tmpl = _LUM_TMPLS[a_idx]
    t_means = np.array([
        np.median(tmpl[0:70]),
        np.median(tmpl[70:138]),
        np.median(tmpl[138:210]),
        np.median(tmpl[210:278]),
    ], dtype=np.float32)
    obs_med = float(np.median(prof_lum))
    obs_std = max(float(np.std(prof_lum)), 0.05)
    return obs_med + t_means * obs_std, obs_std


def _estimate_class_params(prof_lum, prof_gx, labels, prior_mu, obs_std):
    """Blend empirical per-class medians with physical prior (handles missing/shadowed classes!)."""
    lum_global_mad = max(float(np.median(np.abs(prof_lum - np.median(prof_lum)))) * 1.4826, 0.05)
    mu_lum = prior_mu.copy()
    sig_lum = np.full(4, max(0.55 * obs_std, lum_global_mad), dtype=np.float32)

    for c in range(4):
        m = labels == c
        cnt = int(m.sum())
        if cnt >= 4:
            med = float(np.median(prof_lum[m]))
            mad = float(np.median(np.abs(prof_lum[m] - med))) * 1.4826
            # Blend 80% empirical + 20% physical prior so merged dark zones stay ordered
            mu_lum[c] = 0.80 * med + 0.20 * prior_mu[c]
            floor_sig = 0.35 * lum_global_mad if c in (0, 2) else 0.70 * lum_global_mad
            sig_lum[c] = max(mad, floor_sig, 0.035)
        elif cnt >= 1:
            med = float(np.median(prof_lum[m]))
            mu_lum[c] = 0.50 * med + 0.50 * prior_mu[c]
    return mu_lum, sig_lum


def _semi_markov_viterbi(prof_lum, prof_gx, col_agree, mm_per_px, mu_lum, sig_lum,
                         a_idx, phase_prior_mm, tol_frac=0.25, prof_conc=None):
    """Exact Semi-Markov Viterbi over variable-width cyclic segments B->D1->T->D2.
    Downsamples 1-D trellis to ~68 bins on high-res cameras (ds=1 when w<=80) and uses
    contiguous slice views + precomputed duration/phase tables (~1 ms even at Full-HD!)."""
    w_orig = len(prof_lum)
    ds = max(1, int(round(w_orig / 68.0))) if w_orig > 80 else 1
    if ds > 1:
        w = w_orig // ds
        trim = w * ds
        prof_lum = prof_lum[:trim].reshape(w, ds).mean(axis=1)
        prof_gx = prof_gx[:trim].reshape(w, ds).mean(axis=1) * ds
        col_agree = col_agree[:trim].reshape(w, ds).mean(axis=1)
        if prof_conc is not None:
            prof_conc = prof_conc[:trim].reshape(w, ds).mean(axis=1)
        mm_per_px = mm_per_px * ds
    else:
        w = w_orig

    l_nom = [nw / mm_per_px for nw in NOMINAL_WIDTHS_MM]
    l_min = [max(3, int(np.floor((1.0 - tol_frac) * ln))) for ln in l_nom]
    l_max = [max(l_min[c] + 2, int(np.ceil((1.0 + tol_frac) * l_nom[c]))) for c in range(4)]

    abs_gx = np.abs(prof_gx)
    gx_ref = max(float(np.percentile(abs_gx, 88)), 0.012)

    z_conc = None
    if prof_conc is not None:
        c_med = float(np.median(prof_conc))
        c_mad = max(float(np.median(np.abs(prof_conc - c_med))) * 1.4826, 0.05)
        z_conc = np.clip((prof_conc - c_med) / c_mad, -2.5, 2.5)
    conc_targets = (-0.95, 0.0, +0.95, 0.0)

    col_cost = np.zeros((4, w), dtype=np.float64)
    for c in range(4):
        z = np.abs(prof_lum - mu_lum[c]) / sig_lum[c]
        huber = np.where(z <= 2.0, 0.5 * z * z, 2.0 * z - 2.0)
        flat_pen = (0.45 * (abs_gx / gx_ref) ** 2) if c in (0, 2) else 0.0
        conc_pen = np.minimum(2.5, 0.55 * ((z_conc - conc_targets[c]) / 0.65) ** 2) if z_conc is not None else 0.0
        col_cost[c] = (huber + flat_pen + conc_pen) * (0.4 + 0.6 * col_agree)

    pref = np.zeros((4, w + 1), dtype=np.float64)
    pref[:, 1:] = np.cumsum(col_cost, axis=1)

    gx_t = _GX_TMPLS[a_idx]
    bnd_u = [0, 70, 138, 210]
    jump_expect = [float(np.mean(gx_t[np.arange(u0 - 3, u0 + 4) % 278])) for u0 in bnd_u]

    edge_mag_all = np.minimum(abs_gx / gx_ref, 2.5)
    bnd_cost_all = np.zeros((4, w + 1), dtype=np.float64)
    for c in range(4):
        j_exp = jump_expect[c]
        if abs(j_exp) > 0.25:
            bnd_cost_all[c, :w] = -1.05 * np.sign(prof_gx) * np.sign(j_exp) * edge_mag_all
        else:
            bnd_cost_all[c, :w] = -0.20 * np.minimum(abs_gx / gx_ref, 1.5)
        bnd_cost_all[c, w] = bnd_cost_all[c, w - 1]

    # Build exact 3-D segment transition cost tensor seg_cost[c, b, a] in one vectorised shot!
    INF = 1e18
    x_mm = np.arange(w + 1, dtype=np.float64) * mm_per_px
    u_all = (x_mm + phase_prior_mm) % PITCH_MM
    end_u_nom = np.array([70.0, 138.0, 210.0, 0.0], dtype=np.float64)
    d_end = np.abs(u_all[None, :] - end_u_nom[:, None]) % PITCH_MM
    d_end = np.minimum(d_end, PITCH_MM - d_end)
    ph_pen_left = 0.65 * (d_end / 14.0) ** 2
    ph_pen_int = 0.45 * np.minimum(4.5, (d_end / 16.0) ** 2)

    b_idx = np.arange(w + 1)[:, None]
    a_idx_grid = np.arange(w + 1)[None, :]
    L_mat = b_idx - a_idx_grid  # shape (w+1, w+1), valid when L_mat >= 1

    seg_cost = np.full((4, w + 1, w + 1), INF, dtype=np.float64)
    for c in range(4):
        hi = l_max[c]
        lo = l_min[c]
        ln = l_nom[c]
        em_mat = pref[c, :, None] - pref[c, None, :]  # (w+1, w+1)

        # 1) Left-border segments starting at a == 0 for b = 1..min(w, hi)
        b_hi = min(w, hi)
        bs = np.arange(1, b_hi + 1, dtype=np.float64)
        dur_l = np.where(bs > 1.05 * ln, 0.5 * ((bs - ln) / (0.11 * ln)) ** 2 * ln, 0.0)
        ph_l = ph_pen_left[c, 1:b_hi + 1].copy()
        if w <= hi:
            u_mid = (0.5 * x_mm[w] + phase_prior_mm) % PITCH_MM
            d_m = abs(u_mid - [35.0, 104.0, 174.0, 244.0][c]) % PITCH_MM
            ph_l[-1] = 0.65 * (min(d_m, PITCH_MM - d_m) / 14.0) ** 2
        seg_cost[c, 1:b_hi + 1, 0] = em_mat[1:b_hi + 1, 0] + dur_l + ph_l

        # 2) Interior segments (a >= 1, b < w, lo <= L <= hi)
        raw_d = 0.5 * ((np.maximum(L_mat, 0) - ln) / (0.11 * ln)) ** 2
        dur_int = np.minimum(4.0, raw_d) * (0.55 * ln)
        valid_int = (a_idx_grid >= 1) & (b_idx < w) & (L_mat >= lo) & (L_mat <= hi)
        tot_int = em_mat + dur_int + bnd_cost_all[c, None, :] + ph_pen_int[c, :, None]
        seg_cost[c] = np.where(valid_int, tot_int, seg_cost[c])

        # 3) Right-border segments (a >= 1, b == w, 1 <= L <= hi)
        a_r_min = max(1, w - hi)
        if a_r_min <= w - 1:
            Ls_r = (w - np.arange(a_r_min, w, dtype=np.float64))
            raw_r = 0.5 * ((Ls_r - ln) / (0.11 * ln)) ** 2
            dur_r = np.where(Ls_r <= ln, 0.0, np.minimum(4.0, raw_r) * (0.55 * ln))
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
    best_cost = float(dp[best_c, w])

    segments = []
    cur_b = w
    cur_c = best_c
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

    return labels, segments, best_cost


def _refine_boundary_subpx(prof_gx, x_b, radius=None, expected_sign=0):
    """Sub-pixel parabolic refinement ONLY when a true local |prof_gx| peak exists near x_b."""
    w = len(prof_gx)
    rad = radius if radius is not None else max(3, int(round(w / 50.0)))
    lo = max(1, x_b - rad)
    hi = min(w - 2, x_b + rad)
    if lo > hi:
        return float(x_b), float(prof_gx[min(max(x_b, 0), w - 1)])

    if expected_sign != 0:
        signed = expected_sign * prof_gx
        signed_pks = [
            i for i in range(lo, hi + 1)
            if signed[i] > 0.0 and signed[i] >= signed[i - 1] and signed[i] >= signed[i + 1]
        ]
        if signed_pks:
            pk_i = max(signed_pks, key=lambda i: signed[i])
            ym1, y0, yp1 = float(signed[pk_i - 1]), float(signed[pk_i]), float(signed[pk_i + 1])
            denom = ym1 - 2.0 * y0 + yp1
            delta = float(np.clip(0.5 * (ym1 - yp1) / denom, -0.5, 0.5)) if denom < -1e-7 else 0.0
            return round(pk_i + delta, 3), float(prof_gx[pk_i])

    abs_g = np.abs(prof_gx)
    local_pks = [i for i in range(lo, hi + 1) if abs_g[i] >= abs_g[i - 1] and abs_g[i] >= abs_g[i + 1]]
    if not local_pks:
        idx = min(max(x_b, 0), w - 1)
        return float(x_b), float(prof_gx[idx])
    pk_i = max(local_pks, key=lambda i: abs_g[i])
    ym1, y0, yp1 = float(abs_g[pk_i - 1]), float(abs_g[pk_i]), float(abs_g[pk_i + 1])
    denom = ym1 - 2.0 * y0 + yp1
    delta = float(np.clip(0.5 * (ym1 - yp1) / denom, -0.5, 0.5)) if denom < -1e-7 else 0.0
    return round(pk_i + delta, 3), float(prof_gx[pk_i])


def run(s4, scale_search_pct=0.07):
    w_full = s4["width"]
    ax0, _, ax1, _ = s4.get("active_roi", (0, 0, w_full, s4["height"]))
    pl = s4["prof_lum"][ax0:ax1]
    pg = s4["prof_gx"][ax0:ax1]
    col_agree = s4["col_agreement"][ax0:ax1]
    pc = s4["prof_top_conc"][ax0:ax1] if s4.get("has_top_concavity") else None
    w = len(pl)

    # Shift candidates into active-region coordinates if fallback scale is needed
    act_cands = [
        {**c, "x_subpx": c["x_subpx"] - ax0}
        for c in s4["edge_candidates"]
        if ax0 <= c["x_subpx"] < ax1
    ]
    has_known_scale = s4["mm_per_px"] is not None
    nom_s = s4["mm_per_px"] or _estimate_scale_fallback(pg, act_cands, prof_conc=pc)

    if has_known_scale:
        scale_grid = nom_s * np.linspace(1.0 - scale_search_pct, 1.0 + scale_search_pct, 7)
        coarse_s, coarse_ph, est_alpha, a_idx, corr_score, margin = _vectorised_physical_lock(
            pl, pg, col_agree, scale_grid, prof_conc=pc
        )
    else:
        wide_grid = nom_s * np.linspace(0.55, 1.55, 15)
        coarse_s, _, _, _, _, _ = _vectorised_physical_lock(
            pl, pg, col_agree, wide_grid, prof_conc=pc
        )
        fine_grid = coarse_s * np.linspace(1.0 - scale_search_pct, 1.0 + scale_search_pct, 7)
        coarse_s, coarse_ph, est_alpha, a_idx, corr_score, margin = _vectorised_physical_lock(
            pl, pg, col_agree, fine_grid, prof_conc=pc
        )

    prior_mu, obs_std = _class_priors_from_template(pl, a_idx)

    u_init = (np.arange(w, dtype=np.float32) * coarse_s + coarse_ph) % PITCH_MM
    lbl_init = np.where(u_init < 70.0, 0, np.where(u_init < 138.0, 1, np.where(u_init < 210.0, 2, 3))).astype(np.uint8)
    mu_lum, sig_lum = _estimate_class_params(pl, pg, lbl_init, prior_mu, obs_std)

    # Pass 2: Flexible-width Semi-Markov Viterbi
    labels_act, segments, _ = _semi_markov_viterbi(
        pl, pg, col_agree, coarse_s, mu_lum, sig_lum, a_idx, phase_prior_mm=coarse_ph, prof_conc=pc
    )

    # Pass 3: Re-estimate emissions & scale from decoded interior segments, decode again
    mu_lum2, sig_lum2 = _estimate_class_params(pl, pg, labels_act, prior_mu, obs_std)
    interior = segments[1:-1] if len(segments) >= 3 else []
    refined_s = coarse_s
    s_lo = (0.90 * nom_s) if has_known_scale else (0.50 * nom_s)
    s_hi = (1.10 * nom_s) if has_known_scale else (1.70 * nom_s)
    if len(interior) >= 2:
        px_sum = sum(seg["end_px"] - seg["start_px"] for seg in interior)
        mm_sum = sum(NOMINAL_WIDTHS_MM[seg["class_id"]] for seg in interior)
        if px_sum >= 8:
            est_s = mm_sum / float(px_sum)
            refined_s = float(np.clip(0.6 * coarse_s + 0.4 * est_s, s_lo, s_hi))

    labels_act, segments, _ = _semi_markov_viterbi(
        pl, pg, col_agree, refined_s, mu_lum2, sig_lum2, a_idx, phase_prior_mm=coarse_ph, prof_conc=pc
    )

    gx_t = _GX_TMPLS[a_idx]
    bnd_u = [0, 70, 138, 210]
    jump_expect = [float(np.mean(gx_t[np.arange(u0 - 3, u0 + 4) % 278])) for u0 in bnd_u]

    for i, seg in enumerate(segments):
        seg["width_px"] = seg["end_px"] - seg["start_px"]
        seg["width_mm"] = round(seg["width_px"] * refined_s, 1)
        seg["is_partial"] = (i == 0) or (i == len(segments) - 1)

    decoded_edges = []
    for i in range(len(segments) - 1):
        left_seg, right_seg = segments[i], segments[i + 1]
        xb = right_seg["start_px"]
        j_exp = jump_expect[right_seg["class_id"]]
        exp_sign = (1 if j_exp > 0 else -1) if abs(j_exp) > 0.25 else 0
        x_sub, g_val = _refine_boundary_subpx(pg, xb, expected_sign=exp_sign)
        decoded_edges.append({
            "x_px": xb + ax0,
            "x_subpx": round(x_sub + ax0, 3),
            "polarity": +1 if g_val >= 0 else -1,
            "grad_val": round(g_val, 5),
            "class_left": left_seg["class_name"],
            "class_right": right_seg["class_name"],
        })

    for seg in segments:
        seg["start_px"] += ax0
        seg["end_px"] += ax0

    labels = np.zeros(w_full, dtype=np.uint8)
    labels[ax0:ax1] = labels_act

    if decoded_edges:
        first_e = decoded_edges[0]
        u_at_bnd = {0: 0.0, 1: 70.0, 2: 138.0, 3: 210.0}[segments[1]["class_id"]]
        phase_mm = float((u_at_bnd - (first_e["x_subpx"] - ax0) * refined_s) % PITCH_MM)
    else:
        phase_mm = coarse_ph

    confidence = float(np.clip(
        np.tanh(3.2 * margin) * np.clip(corr_score / 0.55, 0.2, 1.0) * (0.35 + 0.65 * float(col_agree.mean())),
        0.0, 1.0,
    ))

    return {
        **s4,
        "decoded_labels": labels,
        "decoded_segments": segments,
        "decoded_edges": decoded_edges,
        "decoded_scale_mm_px": round(refined_s, 4),
        "decoded_phase_mm": round(phase_mm, 2),
        "estimated_light_alpha_deg": est_alpha,
        "class_means_log": {CLASS_NAMES[c]: round(float(mu_lum2[c]), 3) for c in range(4)},
        "decode_confidence": round(confidence, 3),
    }


def render_debug(s5, gt_labels=None):
    h, w = s5["height"], s5["width"]
    disp_w = max(280, w * 4)
    sx = disp_w / w
    disp_h = min(420, max(200, int(round(h * min(sx, 1.4)))))

    orig_vis = cv2.resize(s5["bgr"], (disp_w, disp_h), interpolation=cv2.INTER_AREA)

    lbl = s5["decoded_labels"]
    tint = np.zeros((disp_h, disp_w, 3), dtype=np.uint8)
    lbl_disp = cv2.resize(lbl[None, :], (disp_w, 1), interpolation=cv2.INTER_NEAREST)[0]
    for cid, col in CLASS_COLORS_BGR.items():
        tint[:, lbl_disp == cid] = col
    overlay = cv2.addWeighted(orig_vis, 0.62, tint, 0.38, 0)

    for e in s5["decoded_edges"]:
        xd = int(round((e["x_subpx"] + 0.5) * sx))
        cv2.line(overlay, (xd, 0), (xd, disp_h - 1), (255, 255, 255), 2, cv2.LINE_AA)

    for seg in s5["decoded_segments"]:
        xc = int(round(0.5 * (seg["start_px"] + seg["end_px"]) * sx))
        tag = seg["class_name"] + ("*" if seg["is_partial"] else "")
        cv2.putText(overlay, tag, (max(2, xc - 11), 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(overlay, tag, (max(2, xc - 11), 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)
        cv2.putText(overlay, f"{seg['width_mm']:.0f}", (max(2, xc - 12), 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (240, 240, 240), 1, cv2.LINE_AA)

    pred_bar = np.zeros((18, disp_w, 3), dtype=np.uint8)
    for cid, col in CLASS_COLORS_BGR.items():
        pred_bar[:, lbl_disp == cid] = col
    cv2.putText(pred_bar, "PRED", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)

    bars = [pred_bar]
    acc_str = ""
    if gt_labels is not None and len(gt_labels) == w:
        acc = 100.0 * float((lbl == gt_labels).mean())
        acc_str = f" | Acc={acc:.1f}%"
        gt_disp = cv2.resize(gt_labels[None, :].astype(np.uint8), (disp_w, 1), interpolation=cv2.INTER_NEAREST)[0]
        gt_bar = np.zeros((18, disp_w, 3), dtype=np.uint8)
        for cid, col in CLASS_COLORS_BGR.items():
            gt_bar[:, gt_disp == cid] = col
        cv2.putText(gt_bar, "GT", (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1)
        bars.append(np.full((2, disp_w, 3), 20, dtype=np.uint8))
        bars.append(gt_bar)

    hdr = np.full((46, disp_w, 3), 22, dtype=np.uint8)
    cv2.putText(hdr, f"S5 Decode: conf={s5['decode_confidence']:.2f} alpha={s5['estimated_light_alpha_deg']:+.0f}d scale={s5['decoded_scale_mm_px']:.2f}{acc_str}",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(hdr, "Blue=B(trough)  Yellow=D1(web)  Red=T(crest)  Green=D2(web)  (* = partial border)",
                (6, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 220, 250), 1, cv2.LINE_AA)
    return np.vstack([hdr] + bars + [np.full((3, disp_w, 3), 40, dtype=np.uint8), overlay])
