#!/usr/bin/env python3
"""Strict 5-fold OOF CV for Full 2D Crystal Structure Reconstruction (v2).

Upgrades over v1 (all strictly out-of-fold, zero test leakage):
  1. 6-fold ZNCC ring symmetry detector (z6_min, z6_max) -> eliminates hex <-> rect (sqrt3*a) confusion
  2. Exact 60->120 deg hexagonal cell standardization (r = (x+y)*v1 + y*(v2-v1))
  3. Direct orthogonal-axis ZNCC b_orth extraction (96.33% recall on rect) in BOTH coarse & fine stages
  4. Wider coarse-to-fine pool (36 -> 10) + stronger chemical/GSIG tie-breaking + top-5 prototype c consensus
  5. Strictly OOF Ridge+LightGBM c predictor (adjusts vacuum cleanly while preserving 3D slab geometry)
"""
import io
import itertools
import math
import os
import pickle
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "submission"))

from features_v4 import PTABLE
from fast_stem import parse_query_formula, _OUT_PX
from predict_submission import (
    _EL_GROUP,
    formula_to_gsig,
    fast_sim_vec,
    refine_multiharm_one,
    zncc_map_256,
)
from full_struct_cv import (
    parse_full_answer,
    get_query_stoich_and_gsig,
    generate_element_mappings,
    build_d4_ffts_pair,
    score_sim_128,
    score_sim_256,
    scale_surf_vecs,
    make_atoms,
    _eval_sm_batch,
    compute_oof_a_hat,
)


def analyze_zncc_geometry(img_bytes, a_hat):
    """Single 2D ZNCC call per query image: returns (z6_min, z6_max, orth_b_cands)."""
    img = np.array(Image.open(io.BytesIO(img_bytes)).convert("L"), dtype=np.float64)
    z, nmap = zncc_map_256(img, max_lag=230)
    C = 230
    r0 = a_hat / 0.05
    yy, xx = np.mgrid[-C:C+1, -C:C+1]
    rr = np.hypot(xx, yy)

    # 1. Measure 6-fold rotational symmetry on ring r0
    z6_min, z6_max = -1.0, -1.0
    if 15.0 <= r0 <= 220.0:
        ring = np.where(np.abs(rr - r0) <= 2.5, z, -2.0)
        py, px = np.unravel_index(np.argmax(ring), ring.shape)
        if ring[py, px] > 0.20:
            ang0 = math.atan2(py - C, px - C)
            z6 = []
            for k in range(6):
                ak = ang0 + k * math.pi / 3.0
                tx = int(round(C + r0 * math.cos(ak)))
                ty = int(round(C + r0 * math.sin(ak)))
                if 2 <= tx < 2 * C - 2 and 2 <= ty < 2 * C - 2:
                    z6.append(float(z[ty - 2:ty + 3, tx - 2:tx + 3].max()))
                else:
                    z6.append(-1.0)
            z6_min, z6_max = min(z6), max(z6)

    # 2. Extract orthogonal-axis ZNCC peaks for rectangular/oblique b
    ring_hp = np.where((np.abs(rr - r0) <= 2.5) & (z > 0.25) & ((yy > 0) | ((yy == 0) & (xx > 0))), z, -2.0)
    axes = []
    for _ in range(2):
        py, px = np.unravel_index(np.argmax(ring_hp), ring_hp.shape)
        if ring_hp[py, px] < 0.25:
            break
        axes.append((px - C, py - C))
        ring_hp[max(0, py - 10):py + 11, max(0, px - 10):px + 11] = -2.0
    if not axes:
        axes = [(r0, 0.0), (0.0, r0)]

    cands = []
    Ls = np.arange(30, 225)
    for ux, uy in axes:
        un = math.hypot(ux, uy)
        if un < 1e-6:
            continue
        vx, vy = -uy / un, ux / un
        xs = np.round(C + Ls * vx).astype(np.int32)
        ys = np.round(C + Ls * vy).astype(np.int32)
        prof = np.full(len(Ls), -2.0)
        for k in range(len(Ls)):
            x, y = int(xs[k]), int(ys[k])
            if 3 <= x < 2 * C - 3 and 3 <= y < 2 * C - 3:
                prof[k] = float(z[y - 2:y + 3, x - 2:x + 3].max())
        for k in range(2, len(Ls) - 2):
            pk = prof[k]
            if pk > 0.25 and pk >= prof[k - 1] and pk >= prof[k + 1] and pk >= prof[k - 2] and pk >= prof[k + 2]:
                val = float(Ls[k]) * 0.05
                cands.append((val, pk))
                if val * 2.0 <= 12.0:
                    cands.append((val * 2.0, pk * 0.90))

    cands.sort(key=lambda x: x[1], reverse=True)
    orth_b = []
    for v, zv in cands:
        if all(abs(v - ov) > 0.04 for ov, _ in orth_b):
            orth_b.append((v, zv))
        if len(orth_b) >= 12:
            break
    return z6_min, z6_max, orth_b


_G_PROTOS = _G_SURFS = _G_FEATS = _G_GSIGS = _G_IMGS = _G_QUESTIONS = _G_A_HAT = _G_BY_STOICH = None


def _init_worker(protos, surfs, feats, gsigs, imgs, questions, a_hat, by_stoich):
    global _G_PROTOS, _G_SURFS, _G_FEATS, _G_GSIGS, _G_IMGS, _G_QUESTIONS, _G_A_HAT, _G_BY_STOICH
    _G_PROTOS, _G_SURFS, _G_FEATS, _G_GSIGS = protos, surfs, feats, gsigs
    _G_IMGS, _G_QUESTIONS, _G_A_HAT, _G_BY_STOICH = imgs, questions, a_hat, by_stoich


def _reconstruct_one_v2(args):
    idx, fold_tr_set = args
    q_cnts, q_stoich, q_gsig = get_query_stoich_and_gsig(_G_QUESTIONS[idx])
    q_feat = _G_FEATS[idx]
    a_hat = float(_G_A_HAT[idx])
    is_blank = bool(q_feat["blank"])

    pool = [j for j in _G_BY_STOICH.get(q_stoich, []) if j in fold_tr_set]
    if not pool:
        pool = list(fold_tr_set)[:50]

    q_ltype = q_feat.get("lat_type", 0)
    q_groups = set(_EL_GROUP.get(e, -1) for e in q_cnts)
    q_rcov = float(np.mean([PTABLE.get(e, (20, 1.3, 1.8, 40))[1] for e, c in q_cnts.items() for _ in range(c)]))
    q_eneg = float(np.mean([PTABLE.get(e, (20, 1.3, 1.8, 40))[2] for e, c in q_cnts.items() for _ in range(c)]))
    q_zmean = float(np.mean([PTABLE.get(e, (20, 1.3, 1.8, 40))[0] for e, c in q_cnts.items() for _ in range(c)]))

    # Single 2D ZNCC geometry analysis (6-fold symmetry + orthogonal b peaks)
    if not is_blank:
        z6_min, z6_max, orth_b = analyze_zncc_geometry(_G_IMGS[idx], a_hat)
        f128, f256 = build_d4_ffts_pair(_G_IMGS[idx])
    else:
        z6_min, z6_max, orth_b = -1.0, -1.0, []
        f128, f256 = None, None

    is_strong_hex6 = (z6_min >= 0.88) and ((z6_max - z6_min) <= 0.06)

    # Also merge general image candidates (deduped)
    extra_cands = []
    if not is_blank and q_feat.get("cands"):
        for c in q_feat["cands"]:
            v = float(c["val"]) if isinstance(c, dict) else float(c[0])
            if 1.8 <= v <= 13.0 and all(abs(v - ov) > 0.04 for ov, _ in orth_b):
                extra_cands.append((v, 0.30))

    scored_pool = []
    for j in pool:
        p = _G_PROTOS[j]
        is_gsig = 1.0 if (_G_GSIGS[j] == q_gsig and q_gsig != "") else 0.0
        p_groups = set(_EL_GROUP.get(e, -1) for e in p["cnts"])
        grp_ov = len(q_groups & p_groups) / max(1, len(q_groups))
        if is_strong_hex6:
            lat_ok = 1.0 if p["lcls"] == "hex" else 0.1
        elif q_ltype == 1:
            lat_ok = 1.0 if p["lcls"] == "hex" else 0.1
        elif q_ltype == 2:
            lat_ok = 1.0 if p["lcls"] == "sq" else (0.4 if p["lcls"] == "rect" else 0.0)
        else:
            lat_ok = 1.0 if p["lcls"] in ("rect", "obl") else 0.2
        a_err = abs(math.log(max(a_hat, 1.0) / max(p["a"], 1.0)))
        pre = 2.0 * is_gsig + 0.65 * grp_ov + 0.55 * lat_ok - 1.5 * a_err
        scored_pool.append((pre, is_gsig, j))

    scored_pool.sort(key=lambda x: x[0], reverse=True)
    top_protos, seen = [], set()
    for pre, is_gsig, j in scored_pool:
        if is_gsig > 0.5 and len(top_protos) < 20:
            top_protos.append(j); seen.add(j)
    for pre, is_gsig, j in scored_pool:
        if j not in seen and len(top_protos) < 36:
            top_protos.append(j); seen.add(j)

    def build_b_opts(p, max_n=6, wide=False):
        if p["lcls"] == "hex":
            return [(a_hat, 120.0, False, 0.0, 0.0)]
        if p["lcls"] == "sq":
            return [(a_hat, 90.0, False, 0.0, 0.0)]
        if p["lcls"] == "rect":
            tol = 0.26 if wide else 0.18
            opts = []
            b_rat = a_hat * (p["b"] / p["a"])
            opts.append((b_rat, 90.0, False, 0.0, 0.0))
            for bc, zb in orth_b:
                if abs(bc - b_rat) / max(b_rat, 1.0) <= tol and abs(bc - b_rat) > 0.015:
                    opts.append((bc, 90.0, False, abs(math.log(bc / b_rat)), zb))
            if wide:
                for bc, zb in extra_cands:
                    if abs(bc - b_rat) / max(b_rat, 1.0) <= 0.16 and abs(bc - b_rat) > 0.02:
                        opts.append((bc, 90.0, False, abs(math.log(bc / b_rat)), 0.0))
            b_inv = a_hat * (p["a"] / p["b"])
            if abs(b_inv - b_rat) > 0.05:
                opts.append((b_inv, 90.0, True, 0.02, 0.0))
                for bc, zb in orth_b:
                    if abs(bc - b_inv) / max(b_inv, 1.0) <= tol and abs(bc - b_inv) > 0.015:
                        opts.append((bc, 90.0, True, 0.02 + abs(math.log(bc / b_inv)), zb))
            # Prefer strong orth ZNCC peaks & close ratios
            opts.sort(key=lambda x: x[3] - 0.05 * x[4])
            # Deduplicate (b, swap_xy)
            ded = []
            for o in opts:
                if all(not (o[2] == d[2] and abs(o[0] - d[0]) < 0.02) for d in ded):
                    ded.append(o)
                if len(ded) >= max_n:
                    break
            return ded
        else:
            b_rat = a_hat * (p["b"] / p["a"])
            opts = [(b_rat, p["gamma"], False, 0.0, 0.0)]
            for bc, zb in orth_b:
                if abs(bc - b_rat) / max(b_rat, 1.0) <= 0.15 and abs(bc - b_rat) > 0.015:
                    opts.append((bc, p["gamma"], False, abs(math.log(bc / b_rat)), zb))
            opts.sort(key=lambda x: x[3] - 0.05 * x[4])
            return opts[:4]

    # Stage 1: Fast 128x128 coarse screening over top 36 prototypes (including top orth_b!)
    coarse_ranked = []
    for j in top_protos:
        p = _G_PROTOS[j]
        s = _G_SURFS[j]
        is_gsig = 1.0 if (_G_GSIGS[j] == q_gsig and q_gsig != "") else 0.0
        a_err = abs(math.log(max(a_hat, 1.0) / max(p["a"], 1.0)))
        hex_bonus = (0.045 if p["lcls"] == "hex" else 0.0) if is_strong_hex6 else 0.0
        mappings = generate_element_mappings(p["cnts"], q_cnts, max_perms=6)
        if not mappings:
            continue
        c_b_opts = build_b_opts(p, max_n=3, wide=False)

        best_c = -1e9
        for mp, grp_frac, chem_sc in mappings[:2]:
            znums_s = np.array([PTABLE.get(mp[el], (20,))[0] for el in s["elems"]], dtype=np.float64)
            for b_c, ga_c, sw, b_pen, zb in c_b_opts:
                if f128 is not None:
                    v1_q, v2_q = scale_surf_vecs(p, s, a_hat, b_c, sw)
                    sim = fast_sim_vec(v1_q, v2_q, s["fc2"], znums_s)
                    z128 = score_sim_128(sim, f128)
                else:
                    z128 = 0.0
                sc = (
                    z128 + hex_bonus
                    + 0.075 * is_gsig + 0.06 * grp_frac + 0.025 * chem_sc
                    - 0.11 * a_err - 0.045 * b_pen + 0.015 * zb
                )
                if sc > best_c:
                    best_c = sc
        coarse_ranked.append((best_c, j, mappings))

    coarse_ranked.sort(key=lambda x: x[0], reverse=True)
    fine_pool = coarse_ranked[:10]

    # Stage 2: Exact 256x256 fine scoring over top-10 prototypes x all valid perms x wide orth_b cands
    proto_best_list = []
    best = None
    for _, j, mappings in fine_pool:
        p = _G_PROTOS[j]
        s = _G_SURFS[j]
        is_gsig = 1.0 if (_G_GSIGS[j] == q_gsig and q_gsig != "") else 0.0
        a_err = abs(math.log(max(a_hat, 1.0) / max(p["a"], 1.0)))
        hex_bonus = (0.045 if p["lcls"] == "hex" else 0.0) if is_strong_hex6 else 0.0
        b_opts = build_b_opts(p, max_n=7, wide=True)

        p_best = None
        for mp, grp_frac, chem_sc in mappings:
            znums_s = np.array([PTABLE.get(mp[el], (20,))[0] for el in s["elems"]], dtype=np.float64)
            for b_cand, ga_cand, swap_xy, b_pen, zb in b_opts:
                if f256 is not None:
                    v1_q, v2_q = scale_surf_vecs(p, s, a_hat, b_cand, swap_xy)
                    sim = fast_sim_vec(v1_q, v2_q, s["fc2"], znums_s)
                    z_stem = score_sim_256(sim, f256)
                else:
                    z_stem = 0.0
                score = (
                    z_stem + hex_bonus
                    + 0.075 * is_gsig + 0.06 * grp_frac + 0.025 * chem_sc
                    - 0.11 * a_err - 0.045 * b_pen + 0.015 * zb
                )
                cand_info = {
                    "proto_idx": j, "mp": mp,
                    "a": a_hat, "b": b_cand, "gamma": ga_cand,
                    "swap_xy": swap_xy, "z_stem": z_stem,
                    "is_gsig": is_gsig, "grp_frac": grp_frac,
                    "q_rcov": q_rcov, "q_eneg": q_eneg, "q_zmean": q_zmean,
                    "score": score,
                }
                if p_best is None or score > p_best[0]:
                    p_best = (score, cand_info)
                if best is None or score > best[0]:
                    best = (score, cand_info)
        if p_best is not None:
            proto_best_list.append(p_best)

    proto_best_list.sort(key=lambda x: x[0], reverse=True)
    info = best[1]
    p = _G_PROTOS[info["proto_idx"]]

    # Refine b with Multi-Harmonic 5x5 WLS if non-isotropic and non-blank
    b_final = info["b"]
    if (not is_blank) and p["lcls"] in ("rect", "obl"):
        b_ref = refine_multiharm_one((_G_IMGS[idx], b_final))
        if abs(b_ref - b_final) <= 0.04:
            b_final = b_ref
    info["b"] = b_final

    # Compute top-5 prototype weighted consensus for c, z_span, vac (strictly OOF!)
    top5 = proto_best_list[:5]
    s_max = top5[0][0]
    ws = np.array([math.exp(12.0 * (sc - s_max)) for sc, _ in top5], dtype=np.float64)
    ws /= ws.sum()
    c_top5 = float(sum(w * _G_PROTOS[inf["proto_idx"]]["c"] for w, (_, inf) in zip(ws, top5)))
    zspan_top5 = float(sum(w * _G_PROTOS[inf["proto_idx"]]["z_span"] for w, (_, inf) in zip(ws, top5)))
    vac_top5 = float(sum(w * _G_PROTOS[inf["proto_idx"]]["vac"] for w, (_, inf) in zip(ws, top5)))

    # Initial c (unscaled prototype c, which had best raw MAE in v1)
    s_a = info["a"] / max(p["a"], 0.5)
    s_r = info["q_rcov"] / max(p["rcov_mean"], 0.5)
    z_off_A = p["z_off_A"].copy()
    c_init = float(p["c"])
    z_q = (0.5 + z_off_A / max(c_init, 1.0)) % 1.0

    # Assemble 3D fractional coords (standardize 60 -> 120 deg hex if prototype had gamma==60)
    fc3_q = p["fc3"].copy()
    if p["lcls"] == "hex" and abs(p["gamma"] - 60.0) < 1.5:
        fc3_q[:, 0] = (fc3_q[:, 0] + fc3_q[:, 1]) % 1.0
    elif info["swap_xy"]:
        fc3_q[:, [0, 1]] = fc3_q[:, [1, 0]]
    fc3_q[:, 2] = z_q
    elems_q = [info["mp"][el] for el in p["elems"]]

    # Features for strictly OOF c regressor
    c_feat = np.array([
        p["c"], p["z_span"], p["vac"],
        c_top5, zspan_top5, vac_top5,
        info["a"], b_final, info["gamma"],
        p["a"], p["b"], s_a, s_r,
        len(elems_q), q_rcov, p["rcov_mean"], q_eneg, q_zmean,
        info["z_stem"], info["is_gsig"], info["grp_frac"],
        1.0 if p["lcls"] == "hex" else 0.0,
        1.0 if p["lcls"] == "sq" else 0.0,
        1.0 if p["lcls"] == "rect" else 0.0,
    ], dtype=np.float64)

    return {
        "idx": idx,
        "a": round(info["a"], 2),
        "b": round(b_final, 2),
        "c": round(c_init, 2),
        "alpha": 90.0,
        "beta": 90.0,
        "gamma": round(info["gamma"], 2),
        "elems": elems_q,
        "fc3": fc3_q,
        "z_off_A": z_off_A,
        "z_stem": info["z_stem"],
        "is_gsig": info["is_gsig"],
        "grp_frac": info["grp_frac"],
        "proto_idx": info["proto_idx"],
        "c_feat": c_feat,
    }


def main():
    t0 = time.time()
    print("=== Full 2D Crystal Structure Reconstruction — Strict 5-Fold OOF CV (v2) ===", flush=True)
    df = pd.read_parquet(os.path.join(ROOT, "data/train.parquet"))
    feats = pickle.load(open(os.path.join(ROOT, "cache/train_feats_v5.pkl"), "rb"))["feats"]
    surfs = pickle.load(open(os.path.join(ROOT, "cache/train_surfs.pkl"), "rb"))

    n = len(df)
    protos = [parse_full_answer(ans) for ans in df["answer"]]
    imgs = [x["bytes"] if isinstance(x, dict) else x for x in df["image"]]
    questions = list(df["question"])
    gsigs = [get_query_stoich_and_gsig(q)[2] for q in questions]
    blank = np.array([f["blank"] for f in feats])

    by_stoich = {}
    for i, p in enumerate(protos):
        by_stoich.setdefault(p["stoich"], []).append(i)

    print("[1/4] Computing exact v10+v11 OOF a_hat + Multi-Harmonic WLS...", flush=True)
    a_hat = compute_oof_a_hat(df, feats)
    a_true = np.array([p["a"] for p in protos])
    print(f"      OOF a_hat: valid MAE={np.mean(np.abs(a_true[~blank] - np.round(a_hat[~blank], 2))):.5f} A, "
          f"all MAE={np.mean(np.abs(a_true - np.round(a_hat, 2))):.5f} A ({time.time()-t0:.1f}s)", flush=True)

    print(f"[2/4] Reconstructing all {n} full 3D crystal structures strictly OOF (v2, 8 CPUs)...", flush=True)
    t1 = time.time()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(kf.split(df))
    tasks = []
    for tr_idx, va_idx in splits:
        tr_set = set(int(x) for x in tr_idx)
        for i in va_idx:
            tasks.append((int(i), tr_set))

    with ProcessPoolExecutor(
        max_workers=8,
        initializer=_init_worker,
        initargs=(protos, surfs, feats, gsigs, imgs, questions, a_hat, by_stoich),
    ) as ex:
        res_list = list(ex.map(_reconstruct_one_v2, tasks, chunksize=16))

    preds = [None] * n
    for r in res_list:
        preds[r["idx"]] = r
    print(f"      Reconstructed {n} structures in {time.time()-t1:.1f}s", flush=True)

    # [3/4] Strictly OOF Ridge + LightGBM c predictor (using exact same 5-fold splits!)
    print("[3/4] Fitting strictly OOF Ridge+LGB c predictor (preserving 3D slab thickness)...", flush=True)
    X_c = np.vstack([r["c_feat"] for r in preds])
    y_c = np.array([p["c"] for p in protos], dtype=np.float64)
    c_raw = np.array([r["c"] for r in preds], dtype=np.float64)
    c_oof_ridge = np.zeros(n, dtype=np.float64)
    c_oof_lgb = np.zeros(n, dtype=np.float64)
    for tr_idx, va_idx in splits:
        # Target residual: y_c - c_top1
        res_tr = y_c[tr_idx] - X_c[tr_idx, 0]
        rd = Ridge(alpha=50.0)
        rd.fit(X_c[tr_idx], res_tr)
        c_oof_ridge[va_idx] = X_c[va_idx, 0] + rd.predict(X_c[va_idx])

        gm = lgb.LGBMRegressor(
            objective="mae", n_estimators=220, learning_rate=0.04,
            num_leaves=15, min_child_samples=25, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=5.0, random_state=42, n_jobs=8, verbose=-1,
        )
        gm.fit(X_c[tr_idx], res_tr)
        c_oof_lgb[va_idx] = X_c[va_idx, 0] + gm.predict(X_c[va_idx])

    c_oof_blend = np.clip(0.35 * c_oof_ridge + 0.65 * c_oof_lgb, 14.5, 30.0)
    print(f"      c MAE: raw_top1={np.mean(np.abs(y_c - c_raw)):.5f} A | "
          f"ridge={np.mean(np.abs(y_c - c_oof_ridge)):.5f} A | "
          f"lgb={np.mean(np.abs(y_c - c_oof_lgb)):.5f} A | "
          f"blend={np.mean(np.abs(y_c - np.round(c_oof_blend, 2))):.5f} A", flush=True)

    # Update each predicted structure's c & z_q cleanly (preserving exact 3D slab z_off_A!)
    for i in range(n):
        c_new = round(float(c_oof_blend[i]), 2)
        preds[i]["c"] = c_new
        preds[i]["fc3"][:, 2] = (0.5 + preds[i]["z_off_A"] / max(c_new, 1.0)) % 1.0

    pa = np.array([r["a"] for r in preds]); ta = np.array([p["a"] for p in protos])
    pb = np.array([r["b"] for r in preds]); tb = np.array([p["b"] for p in protos])
    pc = np.array([r["c"] for r in preds]); tc = np.array([p["c"] for p in protos])
    pal = np.array([r["alpha"] for r in preds]); tal = np.array([p["alpha"] for p in protos])
    pbe = np.array([r["beta"] for r in preds]); tbe = np.array([p["beta"] for p in protos])
    pga = np.array([r["gamma"] for r in preds]); tga = np.array([p["gamma"] for p in protos])
    zst = np.array([r["z_stem"] for r in preds])

    print("\n=== Lattice Parameter MAEs (v2, 5-fold OOF CV, N=3155) ===", flush=True)
    print(f"  a     : all={np.mean(np.abs(ta-pa)):.5f} A | valid={np.mean(np.abs(ta[~blank]-pa[~blank])):.5f} A")
    print(f"  b     : all={np.mean(np.abs(tb-pb)):.5f} A | valid={np.mean(np.abs(tb[~blank]-pb[~blank])):.5f} A")
    print(f"  c     : all={np.mean(np.abs(tc-pc)):.5f} A | valid={np.mean(np.abs(tc[~blank]-pc[~blank])):.5f} A")
    print(f"  alpha : all={np.mean(np.abs(tal-pal)):.5f} deg")
    print(f"  beta  : all={np.mean(np.abs(tbe-pbe)):.5f} deg")
    print(f"  gamma : all={np.mean(np.abs(tga-pga)):.5f} deg")
    print(f"  Forward-STEM ZNCC (valid): mean={zst[~blank].mean():.4f}, median={np.median(zst[~blank]):.4f}, p10={np.percentile(zst[~blank], 10):.4f}", flush=True)

    print(f"\n[4/4] Evaluating pymatgen StructureMatcher on all {n} OOF structures...", flush=True)
    t2 = time.time()
    chunks = [[(preds[i], protos[i]) for i in range(k, min(k + 64, n))] for k in range(0, n, 64)]
    sm_res = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for ch_out in ex.map(_eval_sm_batch, chunks):
            sm_res.extend(ch_out)
    sm_res.sort(key=lambda x: x[0])

    n_valid_poscar = sum(1 for x in sm_res if x[5])
    n_form = sum(1 for x in sm_res if x[1])
    lb_rmsds = [x[2] for x in sm_res if x[2] is not None]
    n_std = sum(1 for x in sm_res if x[3])
    n_tgt = sum(1 for x in sm_res if x[4])

    print(f"      StructureMatcher finished in {time.time()-t2:.1f}s")
    print("\n=== Full-Structure Reconstruction Metrics (v2, 5-fold OOF CV, N=3155) ===")
    print(f"  Valid POSCAR rate    : {n_valid_poscar}/{n} ({100*n_valid_poscar/n:.2f}%)")
    print(f"  Exact formula rate   : {n_form}/{n} ({100*n_form/n:.2f}%)")
    print(f"  LB Match (0.3/0.5/10): {len(lb_rmsds)}/{n} ({100*len(lb_rmsds)/n:.2f}%)")
    print(f"  LB RMSD (matched)    : mean={np.mean(lb_rmsds):.5f}, median={np.median(lb_rmsds):.5f}")
    print(f"  Std Match (0.2/0.3/5): {n_std}/{n} ({100*n_std/n:.2f}%)")
    print(f"  Tight Match(.05/.1/2): {n_tgt}/{n} ({100*n_tgt/n:.2f}%)")

    misses = [x[0] for x in sm_res if x[2] is None]
    print(f"\n=== Diagnostics (v2): {len(misses)} LB misses ===")
    print("  Misses by true lattice class:", pd.Series([protos[i]["lcls"] for i in misses]).value_counts().to_dict())
    print(f"  b errors > 0.10 A: {np.sum(np.abs(tb - pb) > 0.10)} (rect: {np.sum((np.abs(tb-pb)>0.10) & np.array([p['lcls']=='rect' for p in protos]))})")
    print(f"  gamma errors > 2.0 deg: {np.sum(np.abs(tga - pga) > 2.0)}")

    pickle.dump({"preds": preds, "sm_res": sm_res}, open(os.path.join(ROOT, "cache/full_struct_v2_oof.pkl"), "wb"))
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
