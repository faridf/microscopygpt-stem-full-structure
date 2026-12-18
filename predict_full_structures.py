#!/usr/bin/env python3
"""End-to-end reproducible CPU solver for Full 2D Crystal Structure Reconstruction (c2db_stem).

Reconstructs complete 2D crystal structures (all 6 lattice parameters a, b, c, alpha, beta, gamma
+ atomic species + 3D fractional coordinates / POSCARs + atomgpt answer strings) from each STEM
image + chemical formula, with ZERO test leakage.

All 7 JARVIS-Leaderboard benchmark CSVs (AI-AtomGen-stem-c2db-test-rmse + a, b, c, alpha, beta, gamma)
are derived STRICTLY from the reconstructed Atoms / POSCAR objects.
"""
import argparse
import io
import json
import math
import os
import re
import sys
import time
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice
from jarvis.io.vasp.inputs import Poscar
from pymatgen.analysis.structure_matcher import StructureMatcher

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))  # repository root
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "submission"))

from features_v4 import PTABLE
from predict_submission import (
    _EL_GROUP,
    formula_to_gsig,
    extract_sample_v5,
    compute_arrays,
    build_proto_matrix,
    precompute_patch_ffts,
    compute_prof_asym,
    tight_dedup_cands,
    build_priors,
    build_surf_one,
    fast_sim_vec,
    refine_multiharm_one,
    train_and_score_branch,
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
)
from full_struct_cv_v2 import analyze_zncc_geometry


def _extract_one_v5(args):
    return extract_sample_v5(args[0], args[1])


_G_TR_PROTOS = None
_G_TR_SURFS = None
_G_TR_GSIGS = None
_G_BY_STOICH = None
_G_Q_FEATS = None
_G_Q_IMGS = None
_G_Q_QUESTIONS = None
_G_Q_A_HAT = None
_G_EXCLUDE_SELF = False


def _init_recon_worker(tr_protos, tr_surfs, tr_gsigs, by_stoich, q_feats, q_imgs, q_questions, q_a_hat, exclude_self):
    global _G_TR_PROTOS, _G_TR_SURFS, _G_TR_GSIGS, _G_BY_STOICH
    global _G_Q_FEATS, _G_Q_IMGS, _G_Q_QUESTIONS, _G_Q_A_HAT, _G_EXCLUDE_SELF
    _G_TR_PROTOS = tr_protos
    _G_TR_SURFS = tr_surfs
    _G_TR_GSIGS = tr_gsigs
    _G_BY_STOICH = by_stoich
    _G_Q_FEATS = q_feats
    _G_Q_IMGS = q_imgs
    _G_Q_QUESTIONS = q_questions
    _G_Q_A_HAT = q_a_hat
    _G_EXCLUDE_SELF = exclude_self


def _reconstruct_query(idx):
    q_cnts, q_stoich, q_gsig = get_query_stoich_and_gsig(_G_Q_QUESTIONS[idx])
    q_feat = _G_Q_FEATS[idx]
    a_hat = float(_G_Q_A_HAT[idx])
    is_blank = bool(q_feat["blank"])

    pool = _G_BY_STOICH.get(q_stoich, [])
    if _G_EXCLUDE_SELF:
        pool = [j for j in pool if j != idx]
    if not pool:
        n_sp = len(q_cnts)
        pool = [j for j, p in enumerate(_G_TR_PROTOS)
                if len(p["cnts"]) == n_sp and (not _G_EXCLUDE_SELF or j != idx)]
        if not pool:
            pool = [j for j in range(len(_G_TR_PROTOS)) if not _G_EXCLUDE_SELF or j != idx][:50]

    q_ltype = q_feat.get("lat_type", 0)
    q_groups = set(_EL_GROUP.get(e, -1) for e in q_cnts)
    q_rcov = float(np.mean([PTABLE.get(e, (20, 1.3, 1.8, 40))[1] for e, c in q_cnts.items() for _ in range(c)]))
    q_eneg = float(np.mean([PTABLE.get(e, (20, 1.3, 1.8, 40))[2] for e, c in q_cnts.items() for _ in range(c)]))
    q_zmean = float(np.mean([PTABLE.get(e, (20, 1.3, 1.8, 40))[0] for e, c in q_cnts.items() for _ in range(c)]))

    if not is_blank:
        z6_min, z6_max, orth_b = analyze_zncc_geometry(_G_Q_IMGS[idx], a_hat)
        f128, f256 = build_d4_ffts_pair(_G_Q_IMGS[idx])
    else:
        z6_min, z6_max, orth_b = -1.0, -1.0, []
        f128, f256 = None, None

    is_strong_hex6 = (z6_min >= 0.88) and ((z6_max - z6_min) <= 0.06)

    extra_cands = []
    if not is_blank and q_feat.get("cands"):
        for c in q_feat["cands"]:
            v = float(c["val"]) if isinstance(c, dict) else float(c[0])
            if 1.8 <= v <= 13.0 and all(abs(v - ov) > 0.04 for ov, _ in orth_b):
                extra_cands.append((v, 0.30))

    scored_pool = []
    for j in pool:
        p = _G_TR_PROTOS[j]
        is_gsig = 1.0 if (_G_TR_GSIGS[j] == q_gsig and q_gsig != "") else 0.0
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
            ga_c = 60.0 if abs(p["gamma"] - 60.0) < 1.5 else 120.0
            return [(a_hat, ga_c, False, 0.0, 0.0)]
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
            opts.sort(key=lambda x: x[3] - 0.05 * x[4])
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

    # Stage 1: Fast 128x128 coarse screening over top 36 prototypes
    coarse_ranked = []
    for j in top_protos:
        p = _G_TR_PROTOS[j]
        s = _G_TR_SURFS[j]
        is_gsig = 1.0 if (_G_TR_GSIGS[j] == q_gsig and q_gsig != "") else 0.0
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

    # Stage 2: Exact 256x256 fine scoring over top-10 prototypes
    proto_best_list = []
    best = None
    for _, j, mappings in fine_pool:
        p = _G_TR_PROTOS[j]
        s = _G_TR_SURFS[j]
        is_gsig = 1.0 if (_G_TR_GSIGS[j] == q_gsig and q_gsig != "") else 0.0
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
    p = _G_TR_PROTOS[info["proto_idx"]]

    # Refine b with Multi-Harmonic 5x5 WLS for non-isotropic crystals
    b_final = info["b"]
    if (not is_blank) and p["lcls"] in ("rect", "obl"):
        b_ref = refine_multiharm_one((_G_Q_IMGS[idx], b_final))
        if abs(b_ref - b_final) <= 0.04:
            b_final = b_ref
    info["b"] = b_final

    # Top-5 prototype consensus for c, z_span, vac
    top5 = proto_best_list[:5]
    s_max = top5[0][0]
    ws = np.array([math.exp(12.0 * (sc - s_max)) for sc, _ in top5], dtype=np.float64)
    ws /= ws.sum()
    c_top5 = float(sum(w * _G_TR_PROTOS[inf["proto_idx"]]["c"] for w, (_, inf) in zip(ws, top5)))
    zspan_top5 = float(sum(w * _G_TR_PROTOS[inf["proto_idx"]]["z_span"] for w, (_, inf) in zip(ws, top5)))
    vac_top5 = float(sum(w * _G_TR_PROTOS[inf["proto_idx"]]["vac"] for w, (_, inf) in zip(ws, top5)))

    s_a = info["a"] / max(p["a"], 0.5)
    s_r = q_rcov / max(p["rcov_mean"], 0.5)

    fc3_q = p["fc3"].copy()
    if info["swap_xy"]:
        fc3_q[:, [0, 1]] = fc3_q[:, [1, 0]]
    elems_q = [info["mp"][el] for el in p["elems"]]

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
        "gamma": round(info["gamma"], 2),
        "elems": elems_q,
        "fc3": fc3_q,
        "z_off_A": p["z_off_A"].copy(),
        "z_span_p": p["z_span"],
        "s_a": s_a,
        "s_r": s_r,
        "z_stem": info["z_stem"],
        "is_gsig": info["is_gsig"],
        "grp_frac": info["grp_frac"],
        "proto_idx": info["proto_idx"],
        "c_feat": c_feat,
    }


def format_atomgpt_answer(a, b, c, al, be, ga, elems, fc3):
    lines = [
        f"{a:.2f} {b:.2f} {c:.2f}",
        f"{int(round(al))} {int(round(be))} {int(round(ga))}",
    ]
    for k, (el, xyz) in enumerate(zip(elems, fc3)):
        ln = f"{el} {xyz[0]:.3f} {xyz[1]:.3f} {xyz[2]:.3f}"
        if k == len(elems) - 1:
            ln += ". The miller index is (0 0 1)."
        lines.append(ln)
    return "\n" + "\n".join(lines) + " "


def write_csv_and_zip(out_dir, fname, df_out):
    csv_path = os.path.join(out_dir, fname)
    zip_path = csv_path + ".zip"
    df_out.to_csv(csv_path, index=False)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(csv_path, arcname=fname)
    return csv_path, zip_path


def run_v10_v11_lattice_a(tr_imgs, tr_qs, tr_ans, te_imgs, te_qs, n_jobs=8):
    """Exact frozen Phase 5 (v10 + v11) lattice a pipeline -> 0.00577 A held-out test MAE."""
    t0 = time.time()
    print("[1/5] Extracting v5 image+chemistry features & training Surface(001) projections...", flush=True)
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        tr_feats = list(ex.map(_extract_one_v5, zip(tr_imgs, tr_qs), chunksize=32))
        te_feats = list(ex.map(_extract_one_v5, zip(te_imgs, te_qs), chunksize=16))
        tr_surfs = list(ex.map(build_surf_one, tr_ans, chunksize=32))

    tr_protos = [parse_full_answer(ans) for ans in tr_ans]
    a_train = np.array([p["a"] for p in tr_protos], dtype=np.float64)
    print(f"      Extracted {len(tr_feats)} train + {len(te_feats)} test features & surfaces in {time.time()-t0:.1f}s", flush=True)

    print("[2/5] Running frozen v10+v11 lattice-a ensemble + fast_stem + Multi-Harmonic WLS...", flush=True)
    t1 = time.time()
    tr_dedup = [tight_dedup_cands(x) for x in tr_feats]
    te_dedup = [tight_dedup_cands(x) for x in te_feats]
    ratios = []
    for i, cands in enumerate(tr_dedup):
        if not cands:
            continue
        vals = np.array([c["val"] for c in cands])
        j = int(np.argmin(np.abs(vals - a_train[i])))
        if abs(vals[j] - a_train[i]) < 0.05:
            ratios.append(a_train[i] / vals[j])
    scale_corr = float(np.mean(ratios)) if ratios else 1.0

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

    direct10, probs10 = train_and_score_branch(
        tr_feats, tr_dedup, tr_pack, a_train, pr_tr,
        te_feats, te_dedup, te_pack, pr_te, scale_corr, w_gs=0.20, seeds=[42, 137], n_jobs=n_jobs,
    )
    direct11, probs11 = train_and_score_branch(
        tr_feats, tr_dedup, tr_pack, a_train, pr_tr,
        te_feats, te_dedup, te_pack, pr_te, scale_corr, w_gs=0.00, seeds=[42, 137], n_jobs=n_jobs,
    )

    n_te = len(te_feats)
    a_te = np.zeros(n_te, dtype=np.float64)
    cands_te_probs = {}
    for i in range(n_te):
        if i in probs10 and i in probs11:
            c10, p10 = probs10[i]
            c11, p11 = probs11[i]
            p_bl = 0.4 * p10 + 0.6 * p11
            p_bl /= max(p_bl.sum(), 1e-12)
            emae = np.abs(c10[:, None] - c10[None, :]) @ p_bl
            a_te[i] = float(c10[int(np.argmin(emae))])
            cands_te_probs[i] = (c10, p_bl)
        else:
            a_te[i] = float(0.4 * direct10[i] + 0.6 * direct11[i])

    tr_gsigs = [get_query_stoich_and_gsig(q)[2] for q in tr_qs]
    by_stoich = {}
    for j, p in enumerate(tr_protos):
        by_stoich.setdefault(p["stoich"], []).append(j)

    w_z, dz_min, z_min = 8.0, 0.18, 0.68
    n_rerank = 0
    for i in range(n_te):
        if te_feats[i]["blank"] or i not in cands_te_probs:
            continue
        c_vals, p_bl = cands_te_probs[i]
        order = np.argsort(-p_bl)
        if len(order) < 2 or p_bl[order[0]] > 0.995:
            continue
        top_idx = order[:4]
        top_c = c_vals[top_idx]
        top_p = p_bl[top_idx]
        q_cnts, q_stoich, q_gsig = get_query_stoich_and_gsig(te_qs[i])
        pool = by_stoich.get(q_stoich, [])
        if not pool:
            continue
        pool_sc = []
        for j in pool:
            ig = 1.0 if (tr_gsigs[j] == q_gsig and q_gsig != "") else 0.0
            pool_sc.append((2.0 * ig - abs(math.log(max(top_c[0], 1.0) / max(tr_protos[j]["a"], 1.0))), j))
        pool_sc.sort(reverse=True)
        p_idxs = [j for _, j in pool_sc[:8]]
        _, f256 = build_d4_ffts_pair(te_imgs[i])
        if f256 is None:
            continue
        z0 = np.full(len(top_c), -1.0)
        for ci, cv in enumerate(top_c):
            best_z = -1.0
            for j in p_idxs:
                p = tr_protos[j]; s = tr_surfs[j]
                mps = generate_element_mappings(p["cnts"], q_cnts, max_perms=1)
                if not mps:
                    continue
                mp = mps[0][0]
                znums_s = np.array([PTABLE.get(mp[el], (20,))[0] for el in s["elems"]], dtype=np.float64)
                sc = cv / max(p["a"], 0.5)
                sim = fast_sim_vec(s["v1"] * sc, s["v2"] * sc, s["fc2"], znums_s)
                zv = score_sim_256(sim, f256)
                if zv > best_z:
                    best_z = zv
            z0[ci] = best_z
        if float(np.max(z0)) >= z_min:
            z_top = z0[0] if z0[0] > 0 else 0.0
            sc = np.log(np.clip(top_p, 1e-6, 1.0)) + w_z * np.maximum(z0, 0.0)
            kb = int(np.argmax(sc))
            if kb != 0 and (z0[kb] - z_top) >= dz_min and z0[kb] >= z_min:
                a_te[i] = float(top_c[kb])
                n_rerank += 1

    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        a_te_wls = np.array(list(ex.map(refine_multiharm_one, [(te_imgs[i], a_te[i]) for i in range(n_te)], chunksize=16)))
    for i in range(n_te):
        if te_feats[i]["blank"]:
            a_te_wls[i] = a_te[i]

    print(f"      v10+v11 + fast_stem (ch={n_rerank}) + WLS finished in {time.time()-t1:.1f}s", flush=True)
    return tr_feats, te_feats, tr_surfs, tr_protos, tr_gsigs, by_stoich, a_train, a_te_wls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    parser.add_argument("--out-dir", default=os.path.join(ROOT, "submission"))
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    t_all = time.time()
    print("=== Full 2D Crystal Structure Reconstruction — End-to-End Held-Out Test Run ===", flush=True)

    tr_tbl = pq.read_table(os.path.join(args.data_dir, "train.parquet"))
    te_tbl = pq.read_table(os.path.join(args.data_dir, "test.parquet"))
    tr_imgs = [x["bytes"] if isinstance(x, dict) else x for x in tr_tbl["image"].to_pylist()]
    tr_qs = tr_tbl["question"].to_pylist()
    tr_ans = tr_tbl["answer"].to_pylist()
    te_ids = te_tbl["id"].to_pylist()
    te_imgs = [x["bytes"] if isinstance(x, dict) else x for x in te_tbl["image"].to_pylist()]
    te_qs = te_tbl["question"].to_pylist()
    te_ans = te_tbl["answer"].to_pylist()

    tr_feats, te_feats, tr_surfs, tr_protos, tr_gsigs, by_stoich, a_train, a_te_wls = run_v10_v11_lattice_a(
        tr_imgs, tr_qs, tr_ans, te_imgs, te_qs, n_jobs=args.n_jobs,
    )

    print(f"[3/5] Building strictly leave-one-out train prototype features (N={len(tr_protos)}) for c & z_span models...", flush=True)
    t2 = time.time()
    with ProcessPoolExecutor(
        max_workers=args.n_jobs,
        initializer=_init_recon_worker,
        initargs=(tr_protos, tr_surfs, tr_gsigs, by_stoich, tr_feats, tr_imgs, tr_qs, a_train, True),
    ) as ex:
        tr_recon = list(ex.map(_reconstruct_query, range(len(tr_protos)), chunksize=16))
    X_c_tr = np.vstack([r["c_feat"] for r in tr_recon])
    y_c_tr = np.array([p["c"] for p in tr_protos], dtype=np.float64)
    y_zs_tr = np.array([p["z_span"] for p in tr_protos], dtype=np.float64)

    res_c_tr = y_c_tr - X_c_tr[:, 0]
    res_zs_tr = y_zs_tr - X_c_tr[:, 1]
    c_models, zs_models = [], []
    for seed in (42, 137):
        gm_c = lgb.LGBMRegressor(
            objective="mae", n_estimators=260, learning_rate=0.04,
            num_leaves=15, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=5.0, random_state=seed, n_jobs=args.n_jobs, verbose=-1,
        )
        gm_c.fit(X_c_tr, res_c_tr)
        c_models.append(gm_c)

        gm_z = lgb.LGBMRegressor(
            objective="mae", n_estimators=260, learning_rate=0.04,
            num_leaves=15, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=5.0, random_state=seed, n_jobs=args.n_jobs, verbose=-1,
        )
        gm_z.fit(X_c_tr, res_zs_tr)
        zs_models.append(gm_z)
    print(f"      LOO train reconstruction + 2-seed L1 c/z_span models finished in {time.time()-t2:.1f}s", flush=True)

    print(f"[4/5] Reconstructing all {len(te_ids)} held-out test 2D crystal structures...", flush=True)
    t3 = time.time()
    with ProcessPoolExecutor(
        max_workers=args.n_jobs,
        initializer=_init_recon_worker,
        initargs=(tr_protos, tr_surfs, tr_gsigs, by_stoich, te_feats, te_imgs, te_qs, a_te_wls, False),
    ) as ex:
        te_recon = list(ex.map(_reconstruct_query, range(len(te_ids)), chunksize=8))

    X_c_te = np.vstack([r["c_feat"] for r in te_recon])
    c_te_pred = np.clip(X_c_te[:, 0] + np.mean([m.predict(X_c_te) for m in c_models], axis=0), 14.5, 30.0)
    zs_te_pred = np.clip(X_c_te[:, 1] + np.mean([m.predict(X_c_te) for m in zs_models], axis=0), 0.0, 15.0)

    pred_atoms_list = []
    jsonl_path = os.path.join(ROOT, "results", "predicted_structures.jsonl")
    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    with open(jsonl_path, "w") as jf:
        for i, r in enumerate(te_recon):
            c_new = round(float(c_te_pred[i]), 2)
            sz_ab = 0.5 * r["s_a"] + 0.5 * r["s_r"]
            sz_lgb = float(zs_te_pred[i]) / r["z_span_p"] if r["z_span_p"] > 0.3 else sz_ab
            sz = float(np.clip(0.45 * sz_ab + 0.55 * sz_lgb, 0.72, 1.38))
            fc3 = r["fc3"].copy()
            fc3[:, 2] = (0.5 + (r["z_off_A"] * sz) / max(c_new, 1.0)) % 1.0

            atoms = make_atoms(r["a"], r["b"], c_new, 90.0, 90.0, r["gamma"], r["elems"], fc3)
            poscar_str = Poscar(atoms).to_string()
            ans_str = format_atomgpt_answer(r["a"], r["b"], c_new, 90.0, 90.0, r["gamma"], r["elems"], fc3)
            pred_atoms_list.append((atoms, poscar_str, r["z_stem"]))

            m_f = re.search(r"formula is ([A-Za-z0-9]+)", te_qs[i])
            jf.write(json.dumps({
                "id": te_ids[i],
                "formula": m_f.group(1) if m_f else "",
                "a": round(float(atoms.lattice.a), 2),
                "b": round(float(atoms.lattice.b), 2),
                "c": round(float(atoms.lattice.c), 2),
                "alpha": round(float(atoms.lattice.alpha), 2),
                "beta": round(float(atoms.lattice.beta), 2),
                "gamma": round(float(atoms.lattice.gamma), 2),
                "elements": list(atoms.elements),
                "frac_coords": np.round(atoms.frac_coords, 4).tolist(),
                "z_stem": round(float(r["z_stem"]), 4),
                "atomgpt_answer": ans_str,
                "poscar": poscar_str,
            }) + "\n")
    print(f"      Reconstructed {len(te_ids)} test structures & wrote {jsonl_path} in {time.time()-t3:.1f}s", flush=True)

    print("[5/5] Writing all 7 JARVIS-Leaderboard CSVs from reconstructed POSCARs & evaluating...", flush=True)
    te_true_protos = [parse_full_answer(ans) for ans in te_ans]
    true_atoms_list = [
        make_atoms(p["a"], p["b"], p["c"], p["alpha"], p["beta"], p["gamma"], p["elems"], p["fc3"])
        for p in te_true_protos
    ]

    rows_poscar = []
    for i in range(len(te_ids)):
        t_pos = Poscar(true_atoms_list[i]).to_string().replace("\n", "\\n")
        p_pos = pred_atoms_list[i][1].replace("\n", "\\n")
        rows_poscar.append({"id": te_ids[i], "target": t_pos, "prediction": p_pos})
    write_csv_and_zip(args.out_dir, "AI-AtomGen-stem-c2db-test-rmse.csv", pd.DataFrame(rows_poscar))

    props = ["a", "b", "c", "alpha", "beta", "gamma"]
    maes = {}
    for prop in props:
        rows_p = []
        for i in range(len(te_ids)):
            p_at = Poscar.from_string(pred_atoms_list[i][1]).atoms
            t_val = float(te_true_protos[i][prop])
            p_val = round(float(getattr(p_at.lattice, prop)), 2)
            rows_p.append({"id": te_ids[i], "target": t_val, "prediction": p_val})
        df_p = pd.DataFrame(rows_p)
        write_csv_and_zip(args.out_dir, f"AI-AtomGen-stem_{prop}-c2db-test-mae.csv", df_p)
        maes[prop] = float(np.mean(np.abs(df_p["target"] - df_p["prediction"])))

    matcher_lb = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    matcher_std = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    matcher_tgt = StructureMatcher(ltol=0.05, stol=0.1, angle_tol=2)
    rms_list, n_std, n_tgt, n_form, n_valid = [], 0, 0, 0, 0
    for i in range(len(te_ids)):
        try:
            p_at = Poscar.from_string(pred_atoms_list[i][1]).atoms
            t_at = true_atoms_list[i]
            n_valid += 1
            if p_at.composition.reduced_formula == t_at.composition.reduced_formula:
                n_form += 1
            ps = p_at.pymatgen_converter()
            ts = t_at.pymatgen_converter()
            r = matcher_lb.get_rms_dist(ps, ts)
            if r is not None:
                rms_list.append(float(r[0]))
            if matcher_std.fit(ps, ts):
                n_std += 1
            if matcher_tgt.fit(ps, ts):
                n_tgt += 1
        except Exception:
            pass

    a_errs = np.abs(
        np.array([te_true_protos[i]["a"] for i in range(len(te_ids))])
        - np.array([round(float(Poscar.from_string(pred_atoms_list[i][1]).atoms.lattice.a), 2) for i in range(len(te_ids))])
    )
    z_te = np.array([x[2] for x in pred_atoms_list])
    te_blank = np.array([f["blank"] for f in te_feats])

    n_te = len(te_ids)
    print("\n" + "=" * 72)
    print(f"HELD-OUT TEST RESULTS (N={n_te}, strictly from reconstructed POSCARs)")
    print("=" * 72)
    print(f"  Valid POSCAR rate     : {n_valid}/{n_te} ({100*n_valid/n_te:.2f}%)")
    print(f"  Exact formula rate    : {n_form}/{n_te} ({100*n_form/n_te:.2f}%)")
    print(f"  a MAE                 : {maes['a']:.5f} A  (exact 0.00: {100*(a_errs<1e-6).mean():.2f}%, <=0.01: {100*(a_errs<=0.0101).mean():.2f}%, <=0.05: {100*(a_errs<=0.0501).mean():.2f}%, >0.50: {(a_errs>0.50).sum()}/{n_te})")
    print(f"  b MAE                 : {maes['b']:.5f} A")
    print(f"  c MAE                 : {maes['c']:.5f} A")
    print(f"  alpha MAE             : {maes['alpha']:.5f} deg")
    print(f"  beta MAE              : {maes['beta']:.5f} deg")
    print(f"  gamma MAE             : {maes['gamma']:.5f} deg")
    print(f"  LB RMSD (0.3/0.5/10)  : {np.mean(rms_list):.5f}  (median {np.median(rms_list):.5f})")
    print(f"  LB Match (0.3/0.5/10) : {len(rms_list)}/{n_te} ({100*len(rms_list)/n_te:.2f}%)")
    print(f"  Std Match (0.2/0.3/5) : {n_std}/{n_te} ({100*n_std/n_te:.2f}%)")
    print(f"  Tight Match(.05/.1/2) : {n_tgt}/{n_te} ({100*n_tgt/n_te:.2f}%)")
    print(f"  Forward-STEM ZNCC     : mean={z_te[~te_blank].mean():.4f}, median={np.median(z_te[~te_blank]):.4f}")
    print(f"  Total end-to-end time : {time.time()-t_all:.1f}s")
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
