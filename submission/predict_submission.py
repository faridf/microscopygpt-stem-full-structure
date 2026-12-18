#!/usr/bin/env python3
"""End-to-end reproducible CPU solver for JARVIS-Leaderboard c2db_stem_a (Phase 5 / v10+v11).

Pipeline (strictly zero test leakage; 5-fold train CV: 0.00897 A valid, 0.01048 A all):
  1. Subpixel 2D ZNCC + FFT + 16x16 folded unit-cell patch & chemistry extraction (features_v4)
     + High-lag axial ZNCC candidate recovery (lag 140..225 px, z >= 0.60 -> 99.81% train oracle recall)
  2. Strictly train-calibrated inlier pixel scale correction + cluster-mean candidate deduplication
  3. 10-level hierarchical LOO target priors + 1D row/col profile asymmetry + two complementary k-NN views:
     - v10 branch: GSIG-boosted prototype retrieval + Full-Scan Exact Isovalent GSIG (with same-LAT & 1x/sq2/2x)
                   + Full-Scan Rectangular-Only Orientation-Preserving D2 (NO transpose) 2D folded-patch k-NN
     - v11 branch: Structure-pure prototype retrieval + same Full-Scan GSIG + Rectangular-Only D2 k-NN
  4. 2-seed bagged 5-model diverse ensemble per branch (XGB-d6, LGB-d6, XGB-d5, LGB-ExtraTrees, XGB-Rank),
     blended 0.4*v10 + 0.6*v11 + Expected-MAE selection
  5. Exact cvn_atoms->Surface(001) + direct fallback per-candidate scale-matched fast_stem (GSIG-weighted)
  6. Symmetry-aware Multi-Harmonic 5x5 WLS subpixel refinement on all non-blank test images
"""
import argparse
import io
import math
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import lightgbm as lgb
import xgboost as xgb
from sklearn.model_selection import KFold
from joblib import Parallel, delayed
from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice
from jarvis.analysis.defects.surface import Surface

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from features_v4 import extract_sample
from fast_stem import (
    parse_poscar_fast, parse_query_formula, substitute_elements_z,
    fast_sim_256, _KERNEL_FFT, _OUT_PX, _PX_SCALE, _VIEW_SIZE,
)

# Precomputed 5x5 quadratic subpixel peak-fitting pseudoinverse
_R2 = 2
_yy2, _xx2 = np.mgrid[-_R2:_R2+1, -_R2:_R2+1]
_X2 = np.column_stack([
    np.ones(_xx2.size), _xx2.ravel(), _yy2.ravel(),
    (_xx2**2).ravel(), (_xx2*_yy2).ravel(), (_yy2**2).ravel(),
])
_PINV2 = np.linalg.pinv(_X2)

# IUPAC periodic-table group map (1..18; Ln=19, Ac=20)
_EL_GROUP = {
    "H": 1, "Li": 1, "Na": 1, "K": 1, "Rb": 1, "Cs": 1, "Fr": 1,
    "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Ra": 2,
    "Sc": 3, "Y": 3,
    "Ti": 4, "Zr": 4, "Hf": 4, "Rf": 4,
    "V": 5, "Nb": 5, "Ta": 5,
    "Cr": 6, "Mo": 6, "W": 6,
    "Mn": 7, "Tc": 7, "Re": 7,
    "Fe": 8, "Ru": 8, "Os": 8,
    "Co": 9, "Rh": 9, "Ir": 9,
    "Ni": 10, "Pd": 10, "Pt": 10,
    "Cu": 11, "Ag": 11, "Au": 11,
    "Zn": 12, "Cd": 12, "Hg": 12,
    "B": 13, "Al": 13, "Ga": 13, "In": 13, "Tl": 13,
    "C": 14, "Si": 14, "Ge": 14, "Sn": 14, "Pb": 14,
    "N": 15, "P": 15, "As": 15, "Sb": 15, "Bi": 15,
    "O": 16, "S": 16, "Se": 16, "Te": 16, "Po": 16,
    "F": 17, "Cl": 17, "Br": 17, "I": 17, "At": 17,
    "He": 18, "Ne": 18, "Ar": 18, "Kr": 18, "Xe": 18, "Rn": 18,
}
for _ln in ["La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu"]:
    _EL_GROUP[_ln] = 19
for _ac in ["Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf"]:
    _EL_GROUP[_ac] = 20


def formula_to_gsig(formula_str):
    pairs = re.findall(r"([A-Z][a-z]?)(\d*)", formula_str)
    counts = {}
    for el, cnt in pairs:
        c = int(cnt) if cnt else 1
        counts[el] = counts.get(el, 0) + c
    if not counts:
        return ""
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    g = max(g, 1)
    grp_cnt = {}
    for el, c in counts.items():
        grp = _EL_GROUP.get(el, 0)
        grp_cnt[grp] = grp_cnt.get(grp, 0) + (c // g)
    return "_".join(f"{k}:{v}" for k, v in sorted(grp_cnt.items()))


def zncc_map_256(img, max_lag=230):
    I = img.astype(np.float64); M = np.ones_like(I); P = 512
    FI = np.fft.rfft2(I, s=(P, P)); FI2 = np.fft.rfft2(I * I, s=(P, P)); FM = np.fft.rfft2(M, s=(P, P))
    def corr(FA, FB): return np.fft.fftshift(np.fft.irfft2(FA * np.conj(FB), s=(P, P)))
    cross = corr(FI, FI); s1 = corr(FI, FM); s2 = corr(FM, FI)
    q1 = corr(FI2, FM); q2 = corr(FM, FI2); n = corr(FM, FM)
    C = P // 2; sl = slice(C - max_lag, C + max_lag + 1)
    cross, s1, s2, q1, q2, n = cross[sl, sl], s1[sl, sl], s2[sl, sl], q1[sl, sl], q2[sl, sl], n[sl, sl]
    num = cross - (s1 * s2) / np.maximum(n, 1.0)
    v1 = np.maximum(q1 - (s1 * s1) / np.maximum(n, 1.0), 1e-12)
    v2 = np.maximum(q2 - (s2 * s2) / np.maximum(n, 1.0), 1e-12)
    return np.where(n >= 350.0, num / np.sqrt(v1 * v2), -1.0), n


def extract_sample_v5(img_bytes, question):
    x = extract_sample(img_bytes, question)
    if x["blank"] or not x["cands"]:
        return x
    img = np.array(Image.open(io.BytesIO(img_bytes)).convert("L"), dtype=np.float64)
    max_lag = 225
    z, _ = zncc_map_256(img, max_lag=max_lag)
    row_strip = z[max_lag - 2:max_lag + 3, max_lag:].max(axis=0)
    col_strip = z[max_lag:, max_lag - 2:max_lag + 3].max(axis=1)
    existing = x["cands"]
    orig_vals = np.array([c["val"] for c in existing], dtype=np.float64)
    ex_vals = orig_vals.copy()
    added = []
    for strip, axis_id in [(row_strip, 0), (col_strip, 1)]:
        peaks = []
        for lag in range(140, max_lag - 1):
            if strip[lag] >= 0.60 and strip[lag] == strip[max(35, lag-4):min(max_lag+1, lag+5)].max():
                y0, y1, y2 = strip[lag-1], strip[lag], strip[lag+1]
                denom = (y0 - 2*y1 + y2)
                delta = float(np.clip(0.5 * (y0 - y2) / denom if abs(denom) > 1e-9 else 0.0, -0.5, 0.5))
                val = (lag + delta) * 0.05
                peaks.append((float(strip[lag]), val, axis_id))
        peaks.sort(key=lambda t: -t[0])
        for zpk, val, ax in peaks[:2]:
            if np.abs(ex_vals - val).min() > 0.05:
                ref = existing[int(np.argmin(np.abs(orig_vals - val)))]
                cf = np.array(ref["c_feats"], dtype=np.float64).copy()
                cf[16] = zpk
                cf[22] = 0.0 if ax == 0 else 90.0
                cf[23] = 90.0 if ax == 0 else 0.0
                added.append({"slot": 24 + ax, "val": float(val), "c_feats": cf})
                ex_vals = np.append(ex_vals, val)
    if added:
        x["cands"] = list(existing) + added
    return x


def build_proto_matrix(feats_list):
    rows = []
    for x in feats_list:
        im = x["img_feats"]
        ff = x["formula_info"]["feats"]
        tpl = x["tpl"] if len(x["tpl"]) == 48 else np.zeros(48, dtype=np.float32)
        geom = np.array([
            im[7], im[8]/120.0, im[12], im[17]*2.0, im[18]*2.0, im[19]*2.0, im[20]*2.0,
            im[38], im[42]*3.0, im[43]*3.0, im[44]*3.0,
            im[45], im[46], im[47]*2.0, im[48], im[49], im[51]/4.0, im[52], im[53],
        ], dtype=np.float32)
        chem = np.array([
            ff[0]/4.0, ff[1]/6.0, ff[8]*1.5, ff[10], ff[14]/20.0,
            ff[20]/3.0, ff[21]/3.0, ff[22]/3.0, ff[23]/3.0, ff[25]*1.5,
            ff[26]*2.0, ff[27]*1.5, ff[28]*1.5, ff[35]*2.0, ff[36]*2.0,
            ff[37]/18.0, ff[38]/18.0, ff[39]/18.0,
        ], dtype=np.float32)
        vec = np.concatenate([geom, chem, tpl * 1.5])
        rows.append(vec / (np.linalg.norm(vec) + 1e-9))
    return np.vstack(rows)


def precompute_patch_ffts(feats_list, key):
    P = np.stack([
        x[key] if (x.get(key) is not None and x[key].shape == (16, 16))
        else np.zeros((16, 16), dtype=np.float32)
        for x in feats_list
    ])
    Fq = np.fft.rfft2(P).astype(np.complex64)
    Pt = np.transpose(P, (0, 2, 1))
    S = np.stack([
        P, P[:, ::-1, :], P[:, :, ::-1], P[:, ::-1, ::-1],
        Pt, Pt[:, ::-1, :], Pt[:, :, ::-1], Pt[:, ::-1, ::-1],
    ], axis=1)
    Fs = np.conj(np.fft.rfft2(S)).astype(np.complex64)
    return P, Fq, Fs


def compute_prof_asym(P_rc):
    N_ = len(P_rc)
    out = np.zeros((N_, 4), dtype=np.float64)
    for i in range(N_):
        p16 = P_rc[i]
        rs = float(p16.mean(axis=1).std())
        cs = float(p16.mean(axis=0).std())
        out[i] = [rs, cs, rs - cs, float(p16.var(axis=1).mean() - p16.var(axis=0).mean())]
    return out


def compute_arrays(feats_list):
    st = np.array([x["formula_info"]["stoich"] for x in feats_list])
    gs = np.array([formula_to_gsig(x["formula_info"]["formula"]) for x in feats_list])
    hg = np.array([x["formula_info"]["heavy_grp"] for x in feats_list])
    ag = np.array([x["formula_info"]["anion_grp"] for x in feats_list])
    lt = np.array([x.get("lat_type", 0) for x in feats_list])
    rm = np.array([x["formula_info"]["feats"][10] for x in feats_list], dtype=np.float64)
    lr = np.array([x["img_feats"][10] if not x["blank"] else 4.0 for x in feats_list], dtype=np.float64)
    lc = np.array([x["img_feats"][11] if not x["blank"] else 4.0 for x in feats_list], dtype=np.float64)
    lu = np.array([x["img_feats"][5]  if not x["blank"] else 4.0 for x in feats_list], dtype=np.float64)
    ar = np.log(np.maximum(lr, 0.5) / np.maximum(lc, 0.5))
    bl = np.array([x["blank"] for x in feats_list])
    rat = np.maximum(lr, lc) / np.maximum(np.minimum(lr, lc), 0.1)
    is_rect = (~bl) & (np.abs(lr - lc) > 0.08) & (np.abs(rat - np.sqrt(3.0)) > 0.035)
    return dict(st=st, gs=gs, hg=hg, ag=ag, lt=lt, rm=rm, lr=lr, lc=lc, lu=lu, ar=ar, bl=bl, is_rect=is_rect)


def compute_knn_branch(tr_pack, a_train, q_pack, exclude_self=False, w_gs=0.20, K=7, M_rerank=48):
    tr_ok = np.where(~tr_pack["bl"])[0]
    P_tr = tr_pack["PM"][tr_ok]
    P_q  = q_pack["PM"]
    sim  = P_q @ P_tr.T

    same_st = (q_pack["st"][:, None] == tr_pack["st"][None, tr_ok]).astype(np.float32)
    same_lt = (q_pack["lt"][:, None] == tr_pack["lt"][None, tr_ok]).astype(np.float32)
    same_gs = (q_pack["gs"][:, None] == tr_pack["gs"][None, tr_ok]).astype(np.float32)
    score = sim + 0.35 * same_st + 0.15 * same_lt + w_gs * same_gs

    pos_map = {int(idx): pos for pos, idx in enumerate(tr_ok)}
    if exclude_self:
        for qi in range(len(P_q)):
            if qi in pos_map:
                score[qi, pos_map[qi]] = -1e9

    M = min(M_rerank, len(tr_ok) - 1)
    topM_pos = np.argpartition(-score, M, axis=1)[:, :M]

    a_tr  = a_train[tr_ok]
    r_tr  = tr_pack["rm"][tr_ok]
    lr_tr = tr_pack["lr"][tr_ok]
    lc_tr = tr_pack["lc"][tr_ok]
    lu_tr = tr_pack["lu"][tr_ok]
    ar_tr = tr_pack["ar"][tr_ok]
    hg_tr = tr_pack["hg"][tr_ok]
    ag_tr = tr_pack["ag"][tr_ok]
    gs_tr = tr_pack["gs"][tr_ok]
    lt_tr = tr_pack["lt"][tr_ok]

    is_Lr_tr = (np.abs(a_tr - lr_tr) < 0.05)
    is_Lc_tr = (np.abs(a_tr - lc_tr) < 0.05)
    rect_tr_ok = tr_pack["is_rect"][tr_ok] & (is_Lr_tr | is_Lc_tr)
    y_tr_Lr  = is_Lr_tr.astype(np.float64)
    y_tr_min = (a_tr < np.maximum(lr_tr, lc_tr) - 0.04).astype(np.float64)
    rat_lr_tr = a_tr / np.maximum(lr_tr, 1.0)
    rat_lu_tr = a_tr / np.maximum(lu_tr, 1.0)
    is_sq2_tr = ((np.abs(rat_lr_tr - np.sqrt(2)) < 0.05) | (np.abs(rat_lu_tr - np.sqrt(2)) < 0.05)).astype(np.float64)
    is_2x_tr  = ((np.abs(rat_lr_tr - 2.0) < 0.06) | (np.abs(rat_lu_tr - 2.0) < 0.06)).astype(np.float64)
    is_1x_tr  = ((np.abs(rat_lr_tr - 1.0) < 0.05) | (np.abs(rat_lu_tr - 1.0) < 0.05)).astype(np.float64)

    by_gs, by_gs_rect, by_st_rect = {}, {}, {}
    for pos, idx in enumerate(tr_ok):
        by_gs.setdefault(tr_pack["gs"][idx], []).append(pos)
        if rect_tr_ok[pos]:
            by_gs_rect.setdefault(tr_pack["gs"][idx], []).append(pos)
            by_st_rect.setdefault(tr_pack["st"][idx], []).append(pos)
    by_gs      = {k: np.array(v, dtype=np.int64) for k, v in by_gs.items()}
    by_gs_rect = {k: np.array(v, dtype=np.int64) for k, v in by_gs_rect.items()}
    by_st_rect = {k: np.array(v, dtype=np.int64) for k, v in by_st_rect.items()}

    FS_RC_tr = tr_pack["FS_RC"]; FS_UV_tr = tr_pack["FS_UV"]
    FS_D2_tr = FS_RC_tr[:, :4];  FS_D2T_tr = FS_RC_tr[:, 4:]
    FQ_RC_q  = q_pack["FQ_RC"];  FQ_UV_q  = q_pack["FQ_UV"]

    out = np.zeros((len(P_q), 49), dtype=np.float64)
    for qi in range(len(P_q)):
        posM = topM_pos[qi]
        scM  = score[qi, posM]
        rq   = q_pack["rm"][qi]
        q_lr = q_pack["lr"][qi]; q_lc = q_pack["lc"][qi]; q_lu = q_pack["lu"][qi]; q_ar = q_pack["ar"][qi]
        self_pos = pos_map.get(qi, -1) if exclude_self else -1

        # Block 1 & 2
        ord1 = np.argsort(-scM)[:K]
        p1, s1 = posM[ord1], scM[ord1]
        w1 = np.exp((s1 - s1[0]) * 12.0); w1 /= (w1.sum() + 1e-12)
        aa1, rr1, lr1, lc1, lu1 = a_tr[p1], r_tr[p1], lr_tr[p1], lc_tr[p1], lu_tr[p1]
        rat_row1 = aa1 / np.maximum(lr1, 1.0); rat_u1 = aa1 / np.maximum(lu1, 1.0)
        r_row_w1 = float(np.sum(w1 * rat_row1)); r_u_w1 = float(np.sum(w1 * rat_u1))
        out[qi, :12] = [
            float(np.sum(w1 * aa1)), float(aa1[0]),
            float(np.sum(w1 * aa1 * (rq / np.maximum(rr1, 0.3)))),
            r_row_w1, r_u_w1, q_lr * r_row_w1, q_lu * r_u_w1,
            float(np.sum(w1 * ((np.abs(rat_row1 - 2.0) < 0.06) | (np.abs(rat_u1 - 2.0) < 0.06)))),
            float(np.sum(w1 * ((np.abs(rat_row1 - np.sqrt(2)) < 0.05) | (np.abs(rat_u1 - np.sqrt(2)) < 0.05)))),
            float(np.sum(w1 * ((np.abs(rat_row1 - 1/np.sqrt(2)) < 0.05) | (np.abs(rat_u1 - 1/np.sqrt(2)) < 0.05)))),
            float(np.sum(w1 * (np.abs(aa1 - np.maximum(lr1, lc1)) < 0.05))),
            float(s1[0]),
        ]

        cc_rc = np.fft.irfft2(FQ_RC_q[qi][None, None] * FS_RC_tr[tr_ok[posM]], s=(16, 16))
        max_rc = cc_rc.max(axis=(2, 3))
        sim_rc_same = max_rc[:, :4].max(axis=1)
        sim_rc_swap = max_rc[:, 4:].max(axis=1)
        sim_rc_best = np.maximum(sim_rc_same, sim_rc_swap)
        sim_uv_best = np.fft.irfft2(FQ_UV_q[qi][None, None] * FS_UV_tr[tr_ok[posM]], s=(16, 16)).max(axis=(2, 3)).max(axis=1)

        sc2 = scM + 0.60 * sim_rc_best + 0.40 * sim_uv_best
        ord2 = np.argsort(-sc2)[:K]
        p2, s2 = posM[ord2], sc2[ord2]
        w2 = np.exp((s2 - s2[0]) * 10.0); w2 /= (w2.sum() + 1e-12)
        aa2, rr2, lr2, lc2, lu2 = a_tr[p2], r_tr[p2], lr_tr[p2], lc_tr[p2], lu_tr[p2]
        rc_same_k, rc_swap_k = sim_rc_same[ord2], sim_rc_swap[ord2]
        rat_row2 = aa2 / np.maximum(lr2, 1.0); rat_u2 = aa2 / np.maximum(lu2, 1.0)
        r_row_w2 = float(np.sum(w2 * rat_row2)); r_u_w2 = float(np.sum(w2 * rat_u2))

        p_on_row = (np.abs(aa2 - lr2) <= np.abs(aa2 - lc2))
        is_same_orient = (rc_same_k >= rc_swap_k)
        q_vote_row = np.where(is_same_orient, p_on_row, ~p_on_row).astype(np.float64)
        p_axis_len = np.where(p_on_row, lr2, lc2)
        q_axis_len = np.where(q_vote_row > 0.5, q_lr, q_lc)
        pred_orient_k = q_axis_len * (aa2 / np.maximum(p_axis_len, 1.0))
        margin = np.abs(rc_same_k - rc_swap_k)
        w_or = w2 * (0.2 + margin * 5.0); w_or /= (w_or.sum() + 1e-12)

        out[qi, 12:28] = [
            float(np.sum(w2 * aa2)), float(aa2[0]),
            float(np.sum(w2 * aa2 * (rq / np.maximum(rr2, 0.3)))),
            r_row_w2, r_u_w2, q_lr * r_row_w2, q_lu * r_u_w2,
            float(np.sum(w2 * ((np.abs(rat_row2 - 2.0) < 0.06) | (np.abs(rat_u2 - 2.0) < 0.06)))),
            float(np.sum(w2 * ((np.abs(rat_row2 - np.sqrt(2)) < 0.05) | (np.abs(rat_u2 - np.sqrt(2)) < 0.05)))),
            float(np.sum(w2 * ((np.abs(rat_row2 - 1/np.sqrt(2)) < 0.05) | (np.abs(rat_u2 - 1/np.sqrt(2)) < 0.05)))),
            float(np.sum(w2 * (np.abs(aa2 - np.maximum(lr2, lc2)) < 0.05))),
            float(s2[0]), float(sim_rc_best[ord2[0]]), float(sim_uv_best[ord2[0]]),
            float(np.sum(w_or * q_vote_row)), float(np.sum(w_or * pred_orient_k)),
        ]

        # Block 3: Full-Scan Exact Isovalent GSIG k-NN with same-LAT bonus
        q_gs = q_pack["gs"][qi]
        gs_pos = by_gs.get(q_gs, None)
        if gs_pos is not None and self_pos >= 0:
            gs_pos = gs_pos[gs_pos != self_pos]
        if gs_pos is not None and len(gs_pos) > 0:
            tr_g = tr_ok[gs_pos]
            z_dir = np.fft.irfft2(FQ_RC_q[qi][None, None] * FS_D2_tr[tr_g], s=(16, 16)).max(axis=(1, 2, 3))
            z_trn = np.fft.irfft2(FQ_RC_q[qi][None, None] * FS_D2T_tr[tr_g], s=(16, 16)).max(axis=(1, 2, 3))
            z_s8  = np.maximum(z_dir, z_trn)
            z_uv  = np.fft.irfft2(FQ_UV_q[qi][None, None] * FS_UV_tr[tr_g], s=(16, 16)).max(axis=(1, 2, 3))
            d_ar_dir = np.abs(ar_tr[gs_pos] - q_ar)
            d_ar_trn = np.abs(ar_tr[gs_pos] + q_ar)
            same_lt_g = (lt_tr[gs_pos] == q_pack["lt"][qi]).astype(np.float64)
            sc_s8 = 0.7 * z_s8 + 0.3 * z_uv + 0.30 * same_lt_g - 0.4 * np.minimum(d_ar_dir, d_ar_trn)
            top_s8 = np.argsort(-sc_s8)[:K]
            ws8 = np.exp((sc_s8[top_s8] - sc_s8[top_s8[0]]) * 15.0); ws8 /= (ws8.sum() + 1e-12)
            p_g8 = gs_pos[top_s8]
            aa_g = a_tr[p_g8]; rr_g = r_tr[p_g8]; lr_g = lr_tr[p_g8]
            a_rcov_g = aa_g * (rq / np.maximum(rr_g, 0.3))
            r_row_g  = float(np.sum(ws8 * (aa_g / np.maximum(lr_g, 1.0))))
            iso_p_1x  = float(np.sum(ws8 * is_1x_tr[p_g8]))
            iso_p_sq2 = float(np.sum(ws8 * is_sq2_tr[p_g8]))
            iso_p_2x  = float(np.sum(ws8 * is_2x_tr[p_g8]))

            p_Lr_d2, p_Lr_tr, p_min_d2, z_d2_max = 0.5, 0.5, 0.5, float(z_s8[top_s8[0]])
            if q_pack["is_rect"][qi]:
                gr_pos = by_gs_rect.get(q_gs, None)
                if gr_pos is not None and self_pos >= 0:
                    gr_pos = gr_pos[gr_pos != self_pos]
                if gr_pos is not None and len(gr_pos) > 0:
                    tr_gr = tr_ok[gr_pos]
                    zd = np.fft.irfft2(FQ_RC_q[qi][None, None] * FS_D2_tr[tr_gr], s=(16, 16)).max(axis=(1, 2, 3))
                    zt = np.fft.irfft2(FQ_RC_q[qi][None, None] * FS_D2T_tr[tr_gr], s=(16, 16)).max(axis=(1, 2, 3))
                    scd = zd - 0.6 * np.abs(ar_tr[gr_pos] - q_ar)
                    sct = zt - 0.6 * np.abs(ar_tr[gr_pos] + q_ar)
                    td = np.argsort(-scd)[:K]
                    wd = np.exp((scd[td] - scd[td[0]]) * 25.0); wd /= (wd.sum() + 1e-12)
                    p_Lr_d2 = float(np.sum(wd * y_tr_Lr[gr_pos[td]]))
                    p_min_d2 = float(np.sum(wd * y_tr_min[gr_pos[td]]))
                    z_d2_max = float(zd[td[0]])
                    is_db = scd >= sct
                    scb = np.where(is_db, scd, sct)
                    vb = np.where(is_db, y_tr_Lr[gr_pos], 1.0 - y_tr_Lr[gr_pos])
                    tb = np.argsort(-scb)[:K]
                    wb = np.exp((scb[tb] - scb[tb[0]]) * 20.0); wb /= (wb.sum() + 1e-12)
                    p_Lr_tr = float(np.sum(wb * vb[tb]))

            out[qi, 28:41] = [
                float(np.sum(ws8 * aa_g)), float(np.sum(ws8 * a_rcov_g)), float(a_rcov_g[0]),
                r_row_g, q_lr * r_row_g, p_Lr_d2, p_Lr_tr, p_min_d2, z_d2_max,
                float(np.log1p(len(gs_pos))), iso_p_1x, iso_p_sq2, iso_p_2x,
            ]
        else:
            out[qi, 28:41] = [out[qi, 12], out[qi, 14], out[qi, 14], out[qi, 15], out[qi, 17],
                              0.5, 0.5, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0]

        # Block 4: Full-Scan RECTANGULAR-ONLY Same-Stoichiometry D2 k-NN
        if q_pack["is_rect"][qi]:
            st_pos = by_st_rect.get(q_pack["st"][qi], None)
            if st_pos is not None and self_pos >= 0:
                st_pos = st_pos[st_pos != self_pos]
            if st_pos is not None and len(st_pos) > 0:
                tr_s = tr_ok[st_pos]
                z_dir = np.fft.irfft2(FQ_RC_q[qi][None, None] * FS_D2_tr[tr_s], s=(16, 16)).max(axis=(1, 2, 3))
                z_trn = np.fft.irfft2(FQ_RC_q[qi][None, None] * FS_D2T_tr[tr_s], s=(16, 16)).max(axis=(1, 2, 3))
                d_ar_dir = np.abs(ar_tr[st_pos] - q_ar)
                d_ar_trn = np.abs(ar_tr[st_pos] + q_ar)
                bonus = (
                    0.15 * (hg_tr[st_pos] == q_pack["hg"][qi]).astype(np.float64)
                    + 0.15 * (ag_tr[st_pos] == q_pack["ag"][qi]).astype(np.float64)
                    + 0.25 * (gs_tr[st_pos] == q_gs).astype(np.float64)
                )
                sc_dir = z_dir - 0.6 * d_ar_dir + bonus
                sc_trn = z_trn - 0.6 * d_ar_trn + bonus
                top_d = np.argsort(-sc_dir)[:K]
                sd = sc_dir[top_d]
                wd25 = np.exp((sd - sd[0]) * 25.0); wd25 /= (wd25.sum() + 1e-12)
                wd10 = np.exp((sd - sd[0]) * 10.0); wd10 /= (wd10.sum() + 1e-12)
                p_sd = st_pos[top_d]
                is_db = sc_dir >= sc_trn
                sc_b = np.where(is_db, sc_dir, sc_trn)
                vote_b = np.where(is_db, y_tr_Lr[st_pos], 1.0 - y_tr_Lr[st_pos])
                top_b = np.argsort(-sc_b)[:K]
                wb = np.exp((sc_b[top_b] - sc_b[top_b[0]]) * 20.0); wb /= (wb.sum() + 1e-12)
                out[qi, 41:49] = [
                    float(np.sum(wd25 * y_tr_Lr[p_sd])),
                    float(np.sum(wd10 * y_tr_Lr[p_sd])),
                    float(np.sum(wb * vote_b[top_b])),
                    float(z_dir[top_d[0]]),
                    float(z_dir[top_d[0]] - z_trn[top_d[0]]),
                    float(y_tr_Lr[p_sd[0]]),
                    float(np.sum(wd10 * a_tr[p_sd] * (rq / np.maximum(r_tr[p_sd], 0.3)))),
                    float(np.sum(wd25 * y_tr_min[p_sd])),
                ]
            else:
                out[qi, 41:49] = [0.5, 0.5, 0.5, 0.0, 0.0, 0.5, out[qi, 14], 0.5]
        else:
            out[qi, 41:49] = [0.5, 0.5, 0.5, 0.0, 0.0, 0.5, out[qi, 14], 0.5]
    return out


def tight_dedup_cands(x):
    if x["blank"] or not x["cands"]:
        return []
    cands = sorted(x["cands"], key=lambda c: c["slot"])
    clusters = []
    for c in cands:
        placed = False
        for cl in clusters:
            if abs(c["val"] - cl[0]["val"]) < 0.004:
                cl.append(c); placed = True; break
        if not placed:
            clusters.append([c])

    L_row = x["img_feats"][10]; L_col = x["img_feats"][11]
    lu = x["img_feats"][5]; lv = x["img_feats"][6]
    L_max_rc = max(L_row, L_col); L_min_rc = min(L_row, L_col)
    ff = x["formula_info"]; area_est = max(ff["area_est"], 1.0); z_max = x["img_feats"][2]

    out = []
    for cl in clusters:
        val = float(np.mean([c["val"] for c in cl]))
        slots = set(c["slot"] for c in cl)
        is_row  = float(0 in slots or abs(val - L_row) < 0.015)
        is_col  = float(1 in slots or abs(val - L_col) < 0.015)
        is_u    = float(2 in slots or abs(val - lu) < 0.015)
        is_v    = float(3 in slots or abs(val - lv) < 0.015)
        is_diag = float(4 in slots or 5 in slots)
        is_2x   = float(any(s in slots for s in (6, 7, 8, 9, 16, 17)) or abs(val / (L_row + 1e-9) - 2.0) < 0.025 or abs(val / (lu + 1e-9) - 2.0) < 0.025)
        is_half = float(10 in slots or 11 in slots or abs(val / (L_row + 1e-9) - 0.5) < 0.025)
        is_sq2  = float(12 in slots or 22 in slots or abs(val / (L_row + 1e-9) - np.sqrt(2)) < 0.025 or abs(val / (lu + 1e-9) - np.sqrt(2)) < 0.025)
        is_isq2 = float(13 in slots or 23 in slots or abs(val / (L_row + 1e-9) - 1/np.sqrt(2)) < 0.025)
        is_sq3  = float(14 in slots or abs(val / (lu + 1e-9) - np.sqrt(3)) < 0.025)
        is_isq3 = float(15 in slots or abs(val / (lu + 1e-9) - 1/np.sqrt(3)) < 0.025)
        is_sub  = float(18 in slots or 19 in slots)
        is_hiax = float(24 in slots or 25 in slots)
        is_max_rc = float(abs(val - L_max_rc) < 0.015)
        is_min_rc = float(abs(val - L_min_rc) < 0.015)
        is_prim = float(is_row > 0 or is_col > 0 or is_u > 0 or is_v > 0)

        cz  = max(c["c_feats"][16] for c in cl)
        cz2 = max(c["c_feats"][17] for c in cl)
        czh = max(c["c_feats"][18] for c in cl)
        ang_row = min(c["c_feats"][22] for c in cl)
        ang_col = min(c["c_feats"][23] for c in cl)
        fft_h = max(c["c_feats"][27] for c in cl)
        cf = np.array([
            val, val / (L_row + 1e-9), val / (L_col + 1e-9),
            val / (lu + 1e-9), val / (lv + 1e-9),
            val / (L_max_rc + 1e-9), val / (L_min_rc + 1e-9),
            val - L_row, val - L_col,
            (val * val) / area_est, (val * L_col) / area_est, (val * L_row) / area_est,
            (val * val) / max(ff["n_atoms"], 1.0),
            is_row, is_col, is_u, is_v, is_diag, is_2x, is_half,
            is_sq2, is_isq2, is_sq3, is_isq3, is_sub, is_hiax, is_max_rc, is_min_rc, is_prim,
            float(len(cl)), cz, cz2, czh, cz2 - cz, cz - czh, cz - z_max,
            ang_row, ang_col, float(ang_row < 4.0), float(ang_col < 4.0), fft_h,
        ], dtype=np.float64)
        out.append({"val": val, "cf": cf, "is_row": is_row, "is_col": is_col,
                    "is_max_rc": is_max_rc, "is_min_rc": is_min_rc,
                    "is_sq2": is_sq2, "is_2x": is_2x, "is_prim": is_prim})
    return out


def build_priors(tr_feats, tr_gs, a_vals, q_feats, q_gs, loo=False):
    global_mean = float(np.mean(a_vals))
    dicts = [({}, {}) for _ in range(10)]
    def get_keys(x, gs_val):
        ff = x["formula_info"]; lt = x.get("lat_type", 0)
        return (
            ff["formula"], ff["stoich"], ff["heavy_el"], ff["anion_el"],
            (ff["heavy_el"], ff["anion_el"]),
            (ff["stoich"], ff["heavy_grp"], ff["anion_grp"]),
            (ff["stoich"], lt),
            (ff["stoich"], ff["heavy_grp"], ff["anion_grp"], lt),
            (ff["stoich"], ff["anion_el"], lt),
            (gs_val, lt),
        )
    for idx, x in enumerate(tr_feats):
        y = float(a_vals[idx])
        for j, k in enumerate(get_keys(x, tr_gs[idx])):
            s, c = dicts[j]; s[k] = s.get(k, 0.0) + y; c[k] = c.get(k, 0) + 1

    r_dicts = [({}, {}) for _ in range(4)]
    for idx, x in enumerate(tr_feats):
        if x["blank"] or x["img_feats"][10] < 1.0: continue
        rat = float(a_vals[idx]) / x["img_feats"][10]
        ks = get_keys(x, tr_gs[idx])
        for rj, kj in enumerate([5, 7, 8, 9]):
            s, c = r_dicts[rj]; s[ks[kj]] = s.get(ks[kj], 0.0) + rat; c[ks[kj]] = c.get(ks[kj], 0) + 1

    out = np.zeros((len(q_feats), 19), dtype=np.float64)
    ms = [1.0, 5.0, 5.0, 5.0, 3.0, 3.0, 5.0, 3.0, 3.0, 2.0]
    for qi, x in enumerate(q_feats):
        ks = get_keys(x, q_gs[qi])
        y = float(a_vals[qi]) if loo else 0.0
        sub = 1 if loo else 0
        vals, cnts = [], []
        for j, k in enumerate(ks):
            d_sum, d_cnt = dicts[j]
            c = d_cnt.get(k, 0) - sub
            if c <= 0: vals.append(global_mean); cnts.append(0.0)
            else:
                s = d_sum.get(k, 0.0) - y
                vals.append((s + ms[j] * global_mean) / (c + ms[j])); cnts.append(float(c))
        L_row = x["img_feats"][10] if not x["blank"] else 0.0
        rat_y = (float(a_vals[qi]) / L_row) if (loo and not x["blank"] and L_row >= 1.0) else 0.0
        rat_sub = 1 if (loo and not x["blank"] and L_row >= 1.0) else 0
        r_vals = []
        for rj, kj in enumerate([5, 7, 8, 9]):
            d_sum, d_cnt = r_dicts[rj]
            c = d_cnt.get(ks[kj], 0) - rat_sub
            if c <= 0: r_vals.append(1.0)
            else:
                s = d_sum.get(ks[kj], 0.0) - rat_y
                r_vals.append((s + 3.0 * 1.0) / (c + 3.0))
        out[qi] = vals + [cnts[0], cnts[4], cnts[5], cnts[7], cnts[9]] + r_vals
    return out


def build_direct_X(feats_list, prof_asym, prior_mat, knn_mat):
    return np.vstack([
        np.concatenate([feats_list[i]["img_feats"], feats_list[i]["formula_info"]["feats"], prof_asym[i], prior_mat[i], knn_mat[i]])
        for i in range(len(feats_list))
    ])


def build_cand_dataset(feats_list, dedup_list, prof_asym, is_rect_arr, prior_mat, direct_pred, knn_mat, scale_corr=1.0, a_true=None):
    X_rows, y_bin, y_rel, groups, meta = [], [], [], [], []
    is_tr = (a_true is not None)
    for i in range(len(feats_list)):
        cands = dedup_list[i]
        if not cands: continue
        pf, dp, kn = prior_mat[i], direct_pred[i], knn_mat[i]
        a_w1, a_t1, a_v1, _, _, pr1, pu1, _, _, _, _, _ = kn[:12]
        a_w2, a_t2, a_v2, _, _, pr2, pu2, _, _, _, _, _, _, _, p_vrow, p_orient = kn[12:28]
        iso_aw, iso_ar, iso_at1, _, iso_Lr, iso_pLr, iso_pLr_tr, iso_pmin, iso_zd2, iso_n, iso_p1x, iso_psq2, iso_p2x = kn[28:41]
        st_pLr25, st_pLr10, st_pLr_tr, st_zd2, st_zdiff, st_top1, st_ar, st_pmin = kn[41:49]

        is_rect_q = bool(is_rect_arr[i])
        vals = np.array([c["val"] * scale_corr for c in cands])
        diffs_dp  = np.abs(vals - dp);       best_dp  = diffs_dp.min()
        diffs_v2  = np.abs(vals - a_v2);     best_v2  = diffs_v2.min()
        diffs_pr2 = np.abs(vals - pr2);      best_pr2 = diffs_pr2.min()
        diffs_pu2 = np.abs(vals - pu2);      best_pu2 = diffs_pu2.min()
        diffs_or  = np.abs(vals - p_orient); best_or  = diffs_or.min()
        diffs_iso = np.abs(vals - iso_ar);   best_iso = diffs_iso.min()
        diffs_st  = np.abs(vals - st_ar);    best_st  = diffs_st.min()

        if is_tr:
            errs = np.abs(vals - a_true[i])
            best_j = int(np.argmin(errs)); min_err = errs[best_j]

        ctx = np.concatenate([feats_list[i]["img_feats"], feats_list[i]["formula_info"]["feats"], prof_asym[i], pf, kn, [dp]])
        for j, c in enumerate(cands):
            v = vals[j]
            ir, ic = c["is_row"], c["is_col"]
            imn, imx = c["is_min_rc"], c["is_max_rc"]
            orient_align = ir * p_vrow + ic * (1.0 - p_vrow)
            if is_rect_q and (ir > 0.5 or ic > 0.5) and not (ir > 0.5 and ic > 0.5):
                st_d2_align25   = ir * st_pLr25  + ic * (1.0 - st_pLr25)
                st_d2_align10   = ir * st_pLr10  + ic * (1.0 - st_pLr10)
                st_d2_align_tr  = ir * st_pLr_tr + ic * (1.0 - st_pLr_tr)
                st_d2_align_t1  = ir * st_top1   + ic * (1.0 - st_top1)
                iso_d2_align    = ir * iso_pLr   + ic * (1.0 - iso_pLr)
                iso_d2_align_tr = ir * iso_pLr_tr + ic * (1.0 - iso_pLr_tr)
                st_min_align    = imn * st_pmin  + imx * (1.0 - st_pmin)
                iso_min_align   = imn * iso_pmin + imx * (1.0 - iso_pmin)
                zdiff_align     = (ir - ic) * st_zdiff
            else:
                st_d2_align25 = st_d2_align10 = st_d2_align_tr = st_d2_align_t1 = 0.5
                iso_d2_align = iso_d2_align_tr = st_min_align = iso_min_align = 0.5
                zdiff_align = 0.0
            iso_type_match = c["is_prim"] * iso_p1x + c["is_sq2"] * iso_psq2 + c["is_2x"] * iso_p2x

            rel = np.array([
                v - dp, abs(v - dp), abs(v - dp) - best_dp, v / (dp + 1e-9),
                v - a_v2, abs(v - a_v2), abs(v - a_v2) - best_v2,
                v - pr2, abs(v - pr2), abs(v - pr2) - best_pr2,
                v - pu2, abs(v - pu2), abs(v - pu2) - best_pu2,
                v - p_orient, abs(v - p_orient), abs(v - p_orient) - best_or,
                orient_align,
                v - a_w1, abs(v - a_w1), v - a_t1, abs(v - a_t1),
                v - pf[0], abs(v - pf[0]), v - pf[5], abs(v - pf[5]),
                v - pf[7], abs(v - pf[7]), v - pf[9], abs(v - pf[9]),
                float(diffs_dp[j] == best_dp), float(diffs_pr2[j] == best_pr2), float(diffs_or[j] == best_or),
                v - iso_ar, abs(v - iso_ar), abs(v - iso_ar) - best_iso, float(diffs_iso[j] == best_iso),
                abs(v - iso_at1), abs(v - iso_Lr),
                v - st_ar, abs(v - st_ar), abs(v - st_ar) - best_st,
                st_d2_align25, st_d2_align10, st_d2_align_tr, st_d2_align_t1,
                iso_d2_align, iso_d2_align_tr, st_min_align, iso_min_align,
                zdiff_align, iso_type_match,
            ], dtype=np.float64)
            X_rows.append(np.concatenate([c["cf"], rel, ctx]))
            meta.append((i, v))
            if is_tr:
                y_bin.append(1 if (j == best_j and min_err < 0.05) else 0)
                if errs[j] < 0.015: r = 4
                elif errs[j] < 0.04: r = 3
                elif errs[j] < 0.12: r = 2
                elif errs[j] < 0.35: r = 1
                else: r = 0
                y_rel.append(r)
        groups.append(len(cands))
    return np.vstack(X_rows), np.array(y_bin, dtype=np.int32), np.array(y_rel, dtype=np.int32), np.array(groups, dtype=np.int32), meta


def build_surf_one(ans_str):
    lines = [l.strip() for l in ans_str.strip().splitlines() if l.strip()]
    a, b, c = map(float, lines[0].split())
    al, be, ga = map(float, lines[1].split())
    lat = Lattice.from_parameters(a, b, c, al, be, ga)
    elems, coords = [], []
    for ln in lines[2:]:
        ps = ln.split()
        if len(ps) >= 4:
            elems.append(ps[0])
            coords.append([float(ps[1].rstrip(".")), float(ps[2].rstrip(".")), float(ps[3].rstrip("."))])
    atoms = Atoms(lattice_mat=lat.matrix, elements=elems, coords=coords, cartesian=False)
    try:
        cvn = atoms.get_conventional_atoms
        surf = Surface(cvn, indices=(0, 0, 1), layers=1, vacuum=18).make_surface()
        lm = np.array(surf.lattice_mat, dtype=np.float64)
        return {
            "v1": lm[0, :2].copy(), "v2": lm[1, :2].copy(),
            "fc2": np.array(surf.frac_coords, dtype=np.float64)[:, :2].copy(),
            "elems": list(surf.elements), "a": a, "b": b, "gamma": ga,
        }
    except Exception:
        lm = np.array(lat.matrix, dtype=np.float64)
        return {
            "v1": lm[0, :2].copy(), "v2": lm[1, :2].copy(),
            "fc2": np.array(coords, dtype=np.float64)[:, :2].copy(),
            "elems": elems, "a": a, "b": b, "gamma": ga,
        }


def fast_sim_vec(v1, v2, fc2, znums):
    L1, L2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if L1 < 0.8 or L2 < 0.8 or L1 > 20.0 or L2 > 20.0 or len(fc2) == 0:
        return None
    if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 1.0:
        return None
    n1 = min(14, int(np.ceil(15.0 / L1)) + 2)
    n2 = min(14, int(np.ceil(15.0 / L2)) + 2)
    zs = znums ** 1.7
    i1 = np.arange(-n1, n1 + 1, dtype=np.float64)
    i2 = np.arange(-n2, n2 + 1, dtype=np.float64)
    g1, g2 = np.meshgrid(i1, i2, indexing="ij")
    shifts = g1.ravel()[:, None] * v1[None, :] + g2.ravel()[:, None] * v2[None, :]
    base_xy = fc2[:, 0:1] * v1[None, :] + fc2[:, 1:2] * v2[None, :]
    pos = (shifts[:, None, :] + base_xy[None, :, :]).reshape(-1, 2)
    weights = np.tile(zs, len(shifts))
    pos += _VIEW_SIZE * 0.5
    m = (pos[:, 0] >= 0.0) & (pos[:, 0] < _VIEW_SIZE) & (pos[:, 1] >= 0.0) & (pos[:, 1] < _VIEW_SIZE)
    pos, weights = pos[m], weights[m]
    if len(pos) == 0:
        return None
    apx = pos / _PX_SCALE
    r0 = np.floor(apx[:, 0]).astype(np.int32); c0 = np.floor(apx[:, 1]).astype(np.int32)
    dr, dc = apx[:, 0] - r0, apx[:, 1] - c0
    r1, c1 = (r0 + 1) & 255, (c0 + 1) & 255; r0, c0 = r0 & 255, c0 & 255
    arr = np.zeros((_OUT_PX, _OUT_PX), dtype=np.float64)
    np.add.at(arr, (r0, c0), weights * (1.0 - dr) * (1.0 - dc))
    np.add.at(arr, (r1, c0), weights * dr * (1.0 - dc))
    np.add.at(arr, (r0, c1), weights * (1.0 - dr) * dc)
    np.add.at(arr, (r1, c1), weights * dr * dc)
    sim = np.fft.irfft2(np.fft.rfft2(arr) * _KERNEL_FFT, s=(_OUT_PX, _OUT_PX)).astype(np.float32)
    sim -= sim.mean()
    nrm = float(np.linalg.norm(sim))
    return sim / nrm if nrm > 1e-6 else None


def refine_multiharm_one(args):
    ib, v0 = args
    if v0 < 1.5 or v0 > 12.0:
        return v0
    img = np.array(Image.open(io.BytesIO(ib)).convert("L"), dtype=np.float64)
    z, nmap = zncc_map_256(img, max_lag=230)
    C = 230; r0_px = v0 / 0.05
    yy, xx = np.mgrid[-C:C+1, -C:C+1]; rr = np.hypot(xx, yy)
    mask_hp = (np.abs(rr - r0_px) <= 2.0) & (z > 0.30) & ((yy > 0) | ((yy == 0) & (xx > 0)))
    if not mask_hp.any():
        return v0
    z_masked = np.where(mask_hp, z, -2.0)
    axes = []
    for _ in range(4):
        py, px = np.unravel_index(np.argmax(z_masked), z_masked.shape)
        if z_masked[py, px] < 0.30: break
        z_pk0 = z_masked[py, px]
        if axes and z_pk0 < 0.75 * axes[0][2]: break
        axes.append((px - C, py - C, z_pk0))
        z_masked[max(0, py-12):py+13, max(0, px-12):px+13] = -2.0
    k_max = int(224.0 / max(r0_px, 15.0))
    ks, lens, ws = [], [], []
    for ux, uy, _ in axes:
        for k in range(1, k_max + 1):
            tx, ty = int(round(C + k * ux)), int(round(C + k * uy))
            if tx < 4 or tx > 2*C - 4 or ty < 4 or ty > 2*C - 4: continue
            p5 = z[ty-2:ty+3, tx-2:tx+3]
            dy0, dx0 = np.unravel_index(np.argmax(p5), (5, 5))
            qy, qx = ty - 2 + dy0, tx - 2 + dx0
            zpk = z[qy, qx]
            if zpk < 0.30 or nmap[qy, qx] < 500: continue
            sub = z[qy-_R2:qy+_R2+1, qx-_R2:qx+_R2+1]
            c = _PINV2 @ sub.ravel()
            det = 4*c[3]*c[5] - c[4]*c[4]
            if det <= 1e-12 or c[3] >= 0: continue
            dx = -(2*c[5]*c[1] - c[4]*c[2]) / det; dy = -(2*c[3]*c[2] - c[4]*c[1]) / det
            if abs(dx) > 1.2 or abs(dy) > 1.2: continue
            L_k = np.hypot(qx - C + dx, qy - C + dy) * 0.05
            if abs(L_k / k - v0) > 0.05: continue
            ks.append(k); lens.append(L_k); ws.append(nmap[qy, qx] * (zpk ** 2))
    if not ks:
        return v0
    ks, lens, ws = np.array(ks), np.array(lens), np.array(ws)
    L_hat = float(np.sum(ws * ks * lens) / np.sum(ws * ks * ks))
    return L_hat if abs(L_hat - v0) <= 0.04 else v0


def logit(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / (e.sum() + 1e-12)


def train_and_score_branch(tr_feats, tr_dedup, tr_pack, a_train, pr_tr,
                           te_feats, te_dedup, te_pack, pr_te,
                           scale_corr, w_gs, seeds, n_jobs):
    knn_tr = compute_knn_branch(tr_pack, a_train, tr_pack, exclude_self=True,  w_gs=w_gs, K=7)
    knn_te = compute_knn_branch(tr_pack, a_train, te_pack, exclude_self=False, w_gs=w_gs, K=7)

    X_tr_d = build_direct_X(tr_feats, tr_pack["prof"], pr_tr, knn_tr)
    X_te_d = build_direct_X(te_feats, te_pack["prof"], pr_te, knn_te)
    dp_tr = np.zeros(len(tr_feats))
    ikf = KFold(n_splits=5, shuffle=True, random_state=42)
    for itr, iva in ikf.split(np.arange(len(tr_feats))):
        m = lgb.LGBMRegressor(objective="regression_l1", n_estimators=400, learning_rate=0.04,
                              num_leaves=31, colsample_bytree=0.7, subsample=0.8,
                              random_state=42, n_jobs=n_jobs, verbose=-1)
        m.fit(X_tr_d[itr], a_train[itr])
        dp_tr[iva] = m.predict(X_tr_d[iva])
    m_dfull = lgb.LGBMRegressor(objective="regression_l1", n_estimators=500, learning_rate=0.04,
                                num_leaves=31, colsample_bytree=0.7, subsample=0.8,
                                random_state=42, n_jobs=n_jobs, verbose=-1)
    m_dfull.fit(X_tr_d, a_train)
    dp_te = m_dfull.predict(X_te_d)

    X_tr_c, y_tr_b, y_tr_r, g_tr, _ = build_cand_dataset(
        tr_feats, tr_dedup, tr_pack["prof"], tr_pack["is_rect"], pr_tr, dp_tr, knn_tr, scale_corr=scale_corr, a_true=a_train
    )
    X_te_c, _, _, _, meta_te = build_cand_dataset(
        te_feats, te_dedup, te_pack["prof"], te_pack["is_rect"], pr_te, dp_te, knn_te, scale_corr=scale_corr, a_true=None
    )

    s_ens_te = np.zeros(len(X_te_c), dtype=np.float64)
    for seed in seeds:
        m_xgb6 = xgb.XGBClassifier(n_estimators=650, learning_rate=0.03, max_depth=6,
                                   subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0,
                                   min_child_weight=3, random_state=seed, n_jobs=n_jobs, eval_metric="logloss")
        m_xgb6.fit(X_tr_c, y_tr_b)
        p_xgb6 = m_xgb6.predict_proba(X_te_c)[:, 1]

        m_lgb6 = lgb.LGBMClassifier(n_estimators=650, learning_rate=0.03, num_leaves=31,
                                    colsample_bytree=0.65, subsample=0.8, subsample_freq=1,
                                    min_child_samples=15, reg_lambda=2.0, random_state=seed,
                                    n_jobs=n_jobs, verbose=-1)
        m_lgb6.fit(X_tr_c, y_tr_b)
        p_lgb6 = m_lgb6.predict_proba(X_te_c)[:, 1]

        m_xgb5 = xgb.XGBClassifier(n_estimators=650, learning_rate=0.03, max_depth=5,
                                   subsample=0.8, colsample_bytree=0.65, reg_lambda=3.0,
                                   min_child_weight=5, random_state=seed + 100, n_jobs=n_jobs, eval_metric="logloss")
        m_xgb5.fit(X_tr_c, y_tr_b)
        p_xgb5 = m_xgb5.predict_proba(X_te_c)[:, 1]

        m_et = lgb.LGBMClassifier(n_estimators=750, learning_rate=0.03, num_leaves=47,
                                  extra_trees=True, colsample_bytree=0.65, subsample=0.8, subsample_freq=1,
                                  min_child_samples=10, reg_lambda=2.0, random_state=seed + 200,
                                  n_jobs=n_jobs, verbose=-1)
        m_et.fit(X_tr_c, y_tr_b)
        p_et = m_et.predict_proba(X_te_c)[:, 1]

        m_xrnk = xgb.XGBRanker(objective="rank:ndcg", n_estimators=600, learning_rate=0.03, max_depth=6,
                               subsample=0.8, colsample_bytree=0.65, reg_lambda=2.0,
                               random_state=seed, n_jobs=n_jobs)
        m_xrnk.fit(X_tr_c, y_tr_r, group=g_tr)
        s_xrnk = m_xrnk.predict(X_te_c)

        s_ens_te += (0.25 * logit(p_xgb6) + 0.25 * logit(p_lgb6) + 0.15 * logit(p_xgb5) + 0.15 * logit(p_et) + 0.20 * s_xrnk) / len(seeds)

    by_i = {}
    for s, (i, v) in zip(s_ens_te, meta_te):
        by_i.setdefault(i, []).append((s, v))
    probs = {}
    for i, lst in by_i.items():
        sc = np.array([x[0] for x in lst])
        vs = np.array([x[1] for x in lst])
        probs[i] = (vs, softmax(sc))
    return dp_te, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    tr_rows = pq.read_table(args.train).to_pylist()
    te_rows = pq.read_table(args.test).to_pylist()
    a_train = np.array([float(r["answer"].strip().split("\n")[0].split()[0]) for r in tr_rows], dtype=np.float64)
    a_test  = np.array([float(r["answer"].strip().split("\n")[0].split()[0]) for r in te_rows], dtype=np.float64)
    b_test  = np.array([float(r["answer"].strip().split("\n")[0].split()[1]) for r in te_rows], dtype=np.float64)
    te_ids  = [r["id"] for r in te_rows]

    print(f"[1/6] Extracting v5 physics, high-lag axial & 16x16 folded unit-cell features ({len(tr_rows)} train, {len(te_rows)} test)...", flush=True)
    tr_feats = Parallel(n_jobs=args.n_jobs)(delayed(extract_sample_v5)(r["image"]["bytes"], r["question"]) for r in tr_rows)
    te_feats = Parallel(n_jobs=args.n_jobs)(delayed(extract_sample_v5)(r["image"]["bytes"], r["question"]) for r in te_rows)
    tr_dedup = [tight_dedup_cands(x) for x in tr_feats]
    te_dedup = [tight_dedup_cands(x) for x in te_feats]
    print(f"      Feature extraction done in {time.time()-t0:.1f}s", flush=True)

    ratios = []
    for i, cands in enumerate(tr_dedup):
        if not cands: continue
        vals = np.array([c["val"] for c in cands])
        j = int(np.argmin(np.abs(vals - a_train[i])))
        if abs(vals[j] - a_train[i]) < 0.05:
            ratios.append(a_train[i] / vals[j])
    scale_corr = float(np.mean(ratios))
    print(f"[2/6] Train-calibrated pixel scale factor: {scale_corr:.6f}", flush=True)

    t1 = time.time()
    tr_pack = compute_arrays(tr_feats)
    te_pack = compute_arrays(te_feats)
    tr_pack["PM"] = build_proto_matrix(tr_feats)
    te_pack["PM"] = build_proto_matrix(te_feats)
    P_rc_tr, tr_pack["FQ_RC"], tr_pack["FS_RC"] = precompute_patch_ffts(tr_feats, "patch_rc")
    P_rc_te, te_pack["FQ_RC"], te_pack["FS_RC"] = precompute_patch_ffts(te_feats, "patch_rc")
    _,       tr_pack["FQ_UV"], tr_pack["FS_UV"] = precompute_patch_ffts(tr_feats, "patch_uv")
    _,       te_pack["FQ_UV"], te_pack["FS_UV"] = precompute_patch_ffts(te_feats, "patch_uv")
    tr_pack["prof"] = compute_prof_asym(P_rc_tr)
    te_pack["prof"] = compute_prof_asym(P_rc_te)

    pr_tr = build_priors(tr_feats, tr_pack["gs"], a_train, tr_feats, tr_pack["gs"], loo=True)
    pr_te = build_priors(tr_feats, tr_pack["gs"], a_train, te_feats, te_pack["gs"], loo=False)
    print(f"[3/6] 10-level priors + FFT/profile precomputation done in {time.time()-t1:.1f}s", flush=True)

    t2 = time.time()
    seeds = [42, 137]
    print("[4/6] Training v10 (w_gs=0.20) + v11 (w_gs=0.00) 2-seed 5-model ensembles (0.4*v10 + 0.6*v11)...", flush=True)
    dp_v10, probs_v10 = train_and_score_branch(
        tr_feats, tr_dedup, tr_pack, a_train, pr_tr,
        te_feats, te_dedup, te_pack, pr_te, scale_corr, w_gs=0.20, seeds=seeds, n_jobs=args.n_jobs,
    )
    dp_v11, probs_v11 = train_and_score_branch(
        tr_feats, tr_dedup, tr_pack, a_train, pr_tr,
        te_feats, te_dedup, te_pack, pr_te, scale_corr, w_gs=0.00, seeds=seeds, n_jobs=args.n_jobs,
    )
    print(f"      v10 + v11 ensembles trained & scored in {time.time()-t2:.1f}s", flush=True)

    w11 = 0.6
    raw_ens = np.zeros(len(te_rows), dtype=np.float64)
    te_probs = {}
    for i in range(len(te_rows)):
        if i not in probs_v11:
            raw_ens[i] = w11 * dp_v11[i] + (1.0 - w11) * dp_v10[i]
            continue
        vs, pr11 = probs_v11[i]
        _,  pr10 = probs_v10[i]
        pr = w11 * pr11 + (1.0 - w11) * pr10
        te_probs[i] = (vs, pr)
        emae = np.array([np.sum(pr * np.abs(v - vs)) for v in vs])
        raw_ens[i] = vs[int(np.argmin(emae))]

    # [5/6] Exact cvn->Surface(001) + direct fallback per-candidate scale-matched fast_stem (GSIG-weighted)
    t3 = time.time()
    trig = []
    for i, (vs, pr) in te_probs.items():
        k1 = int(np.argmax(pr))
        v1, p1 = vs[k1], pr[k1]
        p_far = pr[np.abs(vs - v1) > 0.05].sum()
        if p1 < 0.999 and p_far >= 0.0005:
            trig.append(i)

    raw_sv = raw_ens.copy()
    n_over = 0
    if trig:
        tr_ans = [r["answer"] for r in tr_rows]
        tr_poscars = [parse_poscar_fast(a) for a in tr_ans]
        with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
            tr_surfs = list(ex.map(build_surf_one, tr_ans, chunksize=50))

        FS_RC_tr = tr_pack["FS_RC"]; FQ_RC_te = te_pack["FQ_RC"]
        tr_st = tr_pack["st"]; tr_gs = tr_pack["gs"]; tr_hg = tr_pack["hg"]; tr_ag = tr_pack["ag"]
        tr_lt = tr_pack["lt"]; tr_rm = tr_pack["rm"]; tr_ar = tr_pack["ar"]

        st_indices = {}
        for j, x in enumerate(tr_feats):
            if not x["blank"]:
                st_indices.setdefault(tr_st[j], []).append(j)
        st_indices = {k: np.array(v, dtype=np.int64) for k, v in st_indices.items()}

        for i in trig:
            vs, pr = te_probs[i]
            ord_c = np.argsort(-pr)
            c_vals, c_probs = [], []
            for k in ord_c:
                v = float(vs[k])
                if not any(abs(v - u) < 0.05 for u in c_vals):
                    c_vals.append(v); c_probs.append(float(pr[k]))
                    if len(c_vals) >= 5: break
            xq = te_feats[i]
            cand_tr = st_indices.get(te_pack["st"][i], None)
            if cand_tr is None or len(cand_tr) == 0:
                continue

            q_hg = te_pack["hg"][i]; q_ag = te_pack["ag"][i]; q_gs = te_pack["gs"][i]
            q_lt = te_pack["lt"][i]; q_rm = float(te_pack["rm"][i])
            q_Lr = float(te_pack["lr"][i]); q_Lc = float(te_pack["lc"][i]); q_ar = float(te_pack["ar"][i])

            cc = np.fft.irfft2(FQ_RC_te[i][None, None] * FS_RC_tr[cand_tr], s=(16, 16)).max(axis=(1, 2, 3))
            base_sc = (
                cc + 0.20 * (tr_hg[cand_tr] == q_hg) + 0.20 * (tr_ag[cand_tr] == q_ag)
                + 0.35 * (tr_gs[cand_tr] == q_gs)
                + 0.15 * (tr_lt[cand_tr] == q_lt) - 0.25 * np.abs(tr_ar[cand_tr] - q_ar)
            )
            pa_arr = a_train[cand_tr]
            r_ratio = q_rm / np.maximum(tr_rm[cand_tr], 0.3)

            img = np.array(Image.open(io.BytesIO(te_rows[i]["image"]["bytes"])).convert("L"), dtype=np.float32)
            img -= img.mean()
            nrm = float(np.linalg.norm(img))
            if nrm < 1e-6:
                continue
            img /= nrm
            imgT = img.T
            img_syms = np.stack([
                img, img[::-1,:], img[:,::-1], img[::-1,::-1],
                imgT, imgT[::-1,:], imgT[:,::-1], imgT[::-1,::-1],
            ], axis=0)
            img_ffts_conj = np.conj(np.fft.rfft2(img_syms)).astype(np.complex64)
            q_counts = parse_query_formula(te_rows[i]["question"])

            znccs = np.full(len(c_vals), -1.0, dtype=np.float64)
            for ci, cval in enumerate(c_vals):
                rel_scale = (cval / np.maximum(pa_arr, 1.0)) / np.clip(r_ratio, 0.75, 1.35)
                ok_pos = np.where((rel_scale >= 0.78) & (rel_scale <= 1.28))[0]
                if len(ok_pos) == 0: continue
                sc_c = base_sc[ok_pos] - 0.5 * np.abs(np.log(rel_scale[ok_pos]))
                top_local = ok_pos[np.argsort(-sc_c)[:7]]
                z_best_c = -1.0
                for lp in top_local:
                    pidx = int(cand_tr[lp])
                    sf = tr_surfs[pidx]
                    znums = substitute_elements_z(sf["elems"], q_counts)
                    if znums is None: continue
                    pa, pb, pg = sf["a"], sf["b"], sf["gamma"]
                    scale = cval / max(pa, 1.0)
                    v1, v2 = sf["v1"] * scale, sf["v2"] * scale
                    L1, L2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if abs(L1 - L2) > 0.15 and abs(np.dot(v1, v2) / (L1 * L2 + 1e-9)) < 0.05:
                        q_pair = (q_Lr, q_Lc) if (L1 <= L2) == (q_Lr <= q_Lc) else (q_Lc, q_Lr)
                        if abs(q_pair[0] / L1 - 1.0) < 0.25 and abs(q_pair[1] / L2 - 1.0) < 0.25:
                            v1 = v1 * (q_pair[0] / L1); v2 = v2 * (q_pair[1] / L2)
                    sim = fast_sim_vec(v1, v2, sf["fc2"], znums)
                    z_p = -1.0
                    if sim is not None:
                        z_p = float(np.fft.irfft2(np.fft.rfft2(sim).astype(np.complex64)[None] * img_ffts_conj, s=(256, 256)).max())
                    if z_p < 0.65:
                        pos = tr_poscars[pidx]
                        zn2 = substitute_elements_z(pos["elems"], q_counts)
                        if zn2 is not None:
                            if abs(pa - pb) > 0.05 and abs(pg - 90.0) < 2.0:
                                b_cand = q_Lc if abs(cval - q_Lr) < abs(cval - q_Lc) else q_Lr
                                b_new = b_cand if abs(b_cand / max(pb * scale, 1.0) - 1.0) < 0.25 else pb * scale
                            else:
                                b_new = pb * scale
                            sim2 = fast_sim_256(cval, b_new, pg, pos["fc2"], zn2)
                            if sim2 is not None:
                                z2 = float(np.fft.irfft2(np.fft.rfft2(sim2).astype(np.complex64)[None] * img_ffts_conj, s=(256, 256)).max())
                                if z2 > z_p: z_p = z2
                    if z_p > z_best_c:
                        z_best_c = z_p
                znccs[ci] = z_best_c

            if np.max(znccs) < 0.68:
                continue
            z0 = znccs[0] if znccs[0] > 0 else 0.0
            sc = np.log(np.clip(c_probs, 1e-6, 1.0)) + 8.0 * np.where(znccs > 0, znccs, 0.0)
            best = int(np.argmax(sc))
            if best != 0 and (znccs[best] - z0) >= 0.18 and znccs[best] >= 0.68:
                raw_sv[i] = c_vals[best]
                n_over += 1
    print(f"[5/6] fast_stem physics verification on {len(trig)} test samples ({n_over} overrides) in {time.time()-t3:.1f}s", flush=True)

    # [6/6] Symmetry-aware Multi-Harmonic 5x5 WLS subpixel refinement
    t4 = time.time()
    valid_te = [i for i, x in enumerate(te_feats) if not x["blank"]]
    with ProcessPoolExecutor(max_workers=args.n_jobs) as ex:
        ref_vals = list(ex.map(
            refine_multiharm_one,
            [(te_rows[i]["image"]["bytes"], float(raw_sv[i])) for i in valid_te],
            chunksize=16,
        ))
    raw_final = raw_sv.copy()
    for i, rv in zip(valid_te, ref_vals):
        raw_final[i] = rv
    preds_final = np.round(raw_final, 2)
    print(f"[6/6] Multi-harmonic 5x5 WLS subpixel refinement on {len(valid_te)} test samples in {time.time()-t4:.1f}s", flush=True)

    # Save JARVIS-Leaderboard CSV + ZIP
    csv_path = os.path.join(args.out_dir, "AI-AtomGen-stem_a-c2db-test-mae.csv")
    zip_path = csv_path + ".zip"
    with open(csv_path, "w") as f:
        f.write("id,target,prediction\n")
        for tid, yt, yp in zip(te_ids, a_test, preds_final):
            f.write(f"{tid},{yt:.2f},{yp:.2f}\n")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=os.path.basename(csv_path))

    # Report held-out test metrics
    e_ens = np.abs(np.round(raw_ens, 2) - a_test)
    e_sv  = np.abs(np.round(raw_sv, 2) - a_test)
    e_fin = np.abs(preds_final - a_test)
    print(f"\n=== HELD-OUT TEST EVALUATION ({len(te_rows)} samples, total runtime {time.time()-t0:.1f}s) ===")
    print(f"  Before fast_stem:  MAE = {e_ens.mean():.5f} A")
    print(f"  After  fast_stem:  MAE = {e_sv.mean():.5f} A")
    print(f"  Final (+MultiHarm):MAE = {e_fin.mean():.5f} A")
    print(f"  Median abs error:  {np.median(e_fin):.4f} A")
    print(f"  Exact 0.00 A:      {(e_fin < 1e-6).sum()}/{len(e_fin)} ({100*(e_fin < 1e-6).mean():.2f}%)")
    print(f"  <= 0.01 A:         {(e_fin <= 0.01+1e-6).sum()}/{len(e_fin)} ({100*(e_fin <= 0.01+1e-6).mean():.2f}%)")
    print(f"  <= 0.05 A:         {(e_fin <= 0.05+1e-6).sum()}/{len(e_fin)} ({100*(e_fin <= 0.05+1e-6).mean():.2f}%)")
    print(f"  >  0.50 A:         {(e_fin > 0.50).sum()}/{len(e_fin)}")
    big = [i for i in np.argsort(-e_fin) if e_fin[i] > 0.10]
    print(f"  All test errors > 0.10 A ({len(big)}):")
    for i in big:
        q = te_rows[i]["question"]
        form = q.split("formula is ")[1].split(".")[0] if "formula is " in q else "?"
        rat = preds_final[i] / max(a_test[i], 0.1)
        kind = "A_B_SWAP" if abs(preds_final[i] - b_test[i]) < 0.08 else (
            "SQRT2" if (abs(rat - np.sqrt(2)) < 0.05 or abs(rat - 1/np.sqrt(2)) < 0.05) else (
            "2X/HALF" if (abs(rat - 2.0) < 0.05 or abs(rat - 0.5) < 0.05) else "OTHER"))
        print(f"    {te_ids[i]} ({form:<12}): true_a={a_test[i]:.2f}, true_b={b_test[i]:.2f}, pred={preds_final[i]:.2f}, err={e_fin[i]:.2f} [{kind}]")
    print(f"  Saved: {zip_path}")


if __name__ == "__main__":
    main()
