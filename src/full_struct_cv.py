#!/usr/bin/env python3
"""Strict 5-fold OOF CV for Full 2D Crystal Structure Reconstruction (v1 — fast coarse-to-fine).

Reconstructs complete 2D crystal structures (a, b, c, alpha, beta, gamma + exact
chemical species + 3D fractional coordinates / POSCAR) from STEM image + formula,
anchored to our < 0.01 A OOF lattice a (v10+v11 ensemble + Multi-Harmonic WLS).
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

import numpy as np
import pandas as pd
from PIL import Image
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
)


def parse_full_answer(ans_str):
    lines = [l.strip() for l in ans_str.strip().splitlines() if l.strip()]
    a, b, c = [float(x) for x in lines[0].split()[:3]]
    al, be, ga = [float(x) for x in lines[1].split()[:3]]
    elems, coords = [], []
    for ln in lines[2:]:
        ln = ln.split(". The miller")[0].strip()
        ps = ln.split()
        if len(ps) >= 4:
            elems.append(ps[0])
            coords.append([
                float(ps[1].rstrip(".")),
                float(ps[2].rstrip(".")),
                float(ps[3].rstrip(".")),
            ])
    fc3 = np.array(coords, dtype=np.float64) % 1.0
    if len(fc3) > 0:
        z = fc3[:, 2].copy()
        ang = 2.0 * np.pi * z
        z_mean = (math.atan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2.0 * np.pi)) % 1.0
        dz = ((z - z_mean + 0.5) % 1.0) - 0.5
        z_off_A = dz * c
        z_span = float(z_off_A.max() - z_off_A.min())
    else:
        z_mean, z_off_A, z_span = 0.5, np.zeros(0), 0.0

    cnts = {}
    for el in elems:
        cnts[el] = cnts.get(el, 0) + 1
    g = int(np.gcd.reduce(list(cnts.values()))) if cnts else 1
    stoich = tuple(sorted(v // g for v in cnts.values()))

    eq_ab = abs(a - b) < 0.015
    if eq_ab and (ga >= 118.5 or abs(ga - 60.0) < 1.5):
        lcls = "hex"
    elif eq_ab and abs(ga - 90.0) < 1.5:
        lcls = "sq"
    elif (not eq_ab) and abs(ga - 90.0) < 1.5:
        lcls = "rect"
    else:
        lcls = "obl"

    rcov_mean = float(np.mean([PTABLE.get(e, (20, 1.3, 1.5, 40))[1] for e in elems])) if elems else 1.3
    return {
        "a": a, "b": b, "c": c, "alpha": al, "beta": be, "gamma": ga,
        "elems": elems, "fc3": fc3,
        "z_mean": z_mean, "z_off_A": z_off_A, "z_span": z_span, "vac": c - z_span,
        "stoich": stoich, "cnts": cnts, "lcls": lcls, "rcov_mean": rcov_mean,
    }


def get_query_stoich_and_gsig(question):
    cnts = parse_query_formula(question)
    if not cnts:
        return {}, (), ""
    g = int(np.gcd.reduce(list(cnts.values())))
    stoich = tuple(sorted(v // g for v in cnts.values()))
    m = re.search(r"formula is ([A-Za-z0-9]+)", question)
    gsig = formula_to_gsig(m.group(1)) if m else ""
    return cnts, stoich, gsig


def generate_element_mappings(proto_cnts, q_cnts, max_perms=6):
    pg = int(np.gcd.reduce(list(proto_cnts.values())))
    qg = int(np.gcd.reduce(list(q_cnts.values())))
    p_red = {k: v // pg for k, v in proto_cnts.items()}
    q_red = {k: v // qg for k, v in q_cnts.items()}
    if sorted(p_red.values()) != sorted(q_red.values()):
        return []
    p_by_c, q_by_c = {}, {}
    for el, c in p_red.items():
        p_by_c.setdefault(c, []).append(el)
    for el, c in q_red.items():
        q_by_c.setdefault(c, []).append(el)

    group_keys = sorted(p_by_c.keys())
    per_group_opts = []
    for c in group_keys:
        ps = sorted(p_by_c[c])
        qs = sorted(q_by_c[c])
        if len(ps) == 1:
            per_group_opts.append([(ps[0], qs[0])])
        else:
            opts = [list(zip(ps, q_perm)) for q_perm in itertools.permutations(qs)]
            per_group_opts.append(opts)

    all_maps = []
    n_tot_atoms = sum(proto_cnts.values())
    for combo in itertools.product(*per_group_opts):
        mp = {}
        for item in combo:
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                mp[item[0]] = item[1]
            else:
                for pe, qe in item:
                    mp[pe] = qe
        grp_hits = sum(proto_cnts[pe] for pe, qe in mp.items() if _EL_GROUP.get(pe, -1) == _EL_GROUP.get(qe, -2))
        grp_frac = grp_hits / max(1, n_tot_atoms)
        eneg_diff = np.mean([abs(PTABLE.get(pe, (20, 1.3, 1.8, 40))[2] - PTABLE.get(qe, (20, 1.3, 1.8, 40))[2])
                             for pe, qe in mp.items()])
        rcov_diff = np.mean([abs(PTABLE.get(pe, (20, 1.3, 1.8, 40))[1] - PTABLE.get(qe, (20, 1.3, 1.8, 40))[1])
                             for pe, qe in mp.items()])
        chem_score = grp_frac - 0.15 * eneg_diff - 0.25 * rcov_diff
        all_maps.append((mp, grp_frac, chem_score))

    all_maps.sort(key=lambda x: x[2], reverse=True)
    return all_maps[:max_perms]


def build_d4_ffts_pair(img_bytes):
    """Precompute conj(rfft2) of all 8 D4 orientations at 128x128 (coarse) and 256x256 (fine)."""
    img = np.array(Image.open(io.BytesIO(img_bytes)).convert("L"), dtype=np.float32)
    img -= img.mean()
    nrm = float(np.linalg.norm(img))
    if nrm < 1e-6:
        return None, None
    img /= nrm
    d4_256 = [
        img, np.rot90(img, 1), np.rot90(img, 2), np.rot90(img, 3),
        np.fliplr(img), np.rot90(np.fliplr(img), 1),
        np.rot90(np.fliplr(img), 2), np.rot90(np.fliplr(img), 3),
    ]
    f256 = np.conj(np.fft.rfft2(np.stack(d4_256, axis=0), axes=(1, 2))).astype(np.complex64)

    img128 = 0.25 * (img[0::2, 0::2] + img[0::2, 1::2] + img[1::2, 0::2] + img[1::2, 1::2])
    img128 -= img128.mean()
    n128 = float(np.linalg.norm(img128))
    if n128 < 1e-6:
        return None, f256
    img128 /= n128
    d4_128 = [
        img128, np.rot90(img128, 1), np.rot90(img128, 2), np.rot90(img128, 3),
        np.fliplr(img128), np.rot90(np.fliplr(img128), 1),
        np.rot90(np.fliplr(img128), 2), np.rot90(np.fliplr(img128), 3),
    ]
    f128 = np.conj(np.fft.rfft2(np.stack(d4_128, axis=0), axes=(1, 2))).astype(np.complex64)
    return f128, f256


def score_sim_128(sim256, f128):
    if sim256 is None or f128 is None:
        return -1.0
    s128 = 0.25 * (sim256[0::2, 0::2] + sim256[0::2, 1::2] + sim256[1::2, 0::2] + sim256[1::2, 1::2])
    s128 -= s128.mean()
    nrm = float(np.linalg.norm(s128))
    if nrm < 1e-6:
        return -1.0
    s128 /= nrm
    F = np.fft.rfft2(s128)
    cc = np.fft.irfft2(f128 * F[None, :, :], s=(128, 128), axes=(1, 2))
    return float(cc.max())


def score_sim_256(sim256, f256):
    if sim256 is None or f256 is None:
        return -1.0
    F = np.fft.rfft2(sim256)
    cc = np.fft.irfft2(f256 * F[None, :, :], s=(256, 256), axes=(1, 2))
    return float(cc.max())


def scale_surf_vecs(p, s, a_hat, b_cand, swap_xy):
    v1_base, v2_base = s["v1"], s["v2"]
    if p["lcls"] in ("hex", "sq"):
        sc = a_hat / max(p["a"], 0.5)
        return v1_base * sc, v2_base * sc
    L1_s = float(np.linalg.norm(v1_base))
    L2_s = float(np.linalg.norm(v2_base))
    v1_is_a = abs(L1_s - p["a"]) < 0.08 and abs(L2_s - p["b"]) < 0.08
    v1_is_b = abs(L1_s - p["b"]) < 0.08 and abs(L2_s - p["a"]) < 0.08
    if not swap_xy:
        sa = a_hat / max(p["a"], 0.5)
        sb = b_cand / max(p["b"], 0.5)
    else:
        sa = b_cand / max(p["a"], 0.5)
        sb = a_hat / max(p["b"], 0.5)
    if v1_is_a:
        return v1_base * sa, v2_base * sb
    if v1_is_b:
        return v1_base * sb, v2_base * sa
    sc = 0.5 * (sa + sb)
    return v1_base * sc, v2_base * sc


_G_PROTOS = _G_SURFS = _G_FEATS = _G_GSIGS = _G_IMGS = _G_QUESTIONS = _G_A_HAT = _G_BY_STOICH = None


def _init_worker(protos, surfs, feats, gsigs, imgs, questions, a_hat, by_stoich):
    global _G_PROTOS, _G_SURFS, _G_FEATS, _G_GSIGS, _G_IMGS, _G_QUESTIONS, _G_A_HAT, _G_BY_STOICH
    _G_PROTOS, _G_SURFS, _G_FEATS, _G_GSIGS = protos, surfs, feats, gsigs
    _G_IMGS, _G_QUESTIONS, _G_A_HAT, _G_BY_STOICH = imgs, questions, a_hat, by_stoich


def _reconstruct_one(args):
    idx, fold_tr_set = args
    q_cnts, q_stoich, q_gsig = get_query_stoich_and_gsig(_G_QUESTIONS[idx])
    q_feat = _G_FEATS[idx]
    a_hat = float(_G_A_HAT[idx])
    is_blank = bool(q_feat["blank"])

    pool = [j for j in _G_BY_STOICH.get(q_stoich, []) if j in fold_tr_set]
    if not pool:
        pool = list(fold_tr_set)[:50]

    # features_v4 lat_type: 1=hex, 2=sq, 0=rect/obl
    q_ltype = q_feat.get("lat_type", 0)
    q_groups = set(_EL_GROUP.get(e, -1) for e in q_cnts)
    q_rcov = float(np.mean([PTABLE.get(e, (20, 1.3, 1.8, 40))[1] for e, c in q_cnts.items() for _ in range(c)]))

    scored_pool = []
    for j in pool:
        p = _G_PROTOS[j]
        is_gsig = 1.0 if (_G_GSIGS[j] == q_gsig and q_gsig != "") else 0.0
        p_groups = set(_EL_GROUP.get(e, -1) for e in p["cnts"])
        grp_ov = len(q_groups & p_groups) / max(1, len(q_groups))
        if q_ltype == 1:
            lat_ok = 1.0 if p["lcls"] == "hex" else 0.0
        elif q_ltype == 2:
            lat_ok = 1.0 if p["lcls"] == "sq" else (0.4 if p["lcls"] == "rect" else 0.0)
        else:
            lat_ok = 1.0 if p["lcls"] in ("rect", "obl") else 0.2
        a_err = abs(math.log(max(a_hat, 1.0) / max(p["a"], 1.0)))
        pre = 2.0 * is_gsig + 0.6 * grp_ov + 0.5 * lat_ok - 1.5 * a_err
        scored_pool.append((pre, is_gsig, j))

    scored_pool.sort(key=lambda x: x[0], reverse=True)
    top_protos, seen = [], set()
    for pre, is_gsig, j in scored_pool:
        if is_gsig > 0.5 and len(top_protos) < 16:
            top_protos.append(j); seen.add(j)
    for pre, is_gsig, j in scored_pool:
        if j not in seen and len(top_protos) < 28:
            top_protos.append(j); seen.add(j)

    f128, f256 = (None, None) if is_blank else build_d4_ffts_pair(_G_IMGS[idx])

    img_cands = []
    if not is_blank and q_feat.get("cands"):
        for c in q_feat["cands"]:
            v = float(c["val"]) if isinstance(c, dict) else float(c[0])
            if 1.8 <= v <= 13.0:
                img_cands.append(v)
        img_cands.sort()
        ded = []
        for v in img_cands:
            if not ded or v - ded[-1] > 0.02:
                ded.append(v)
        img_cands = ded

    # Stage 1: Fast 128x128 coarse screening of top_protos (top 2 chemical mappings, primary b)
    coarse_ranked = []
    for j in top_protos:
        p = _G_PROTOS[j]
        s = _G_SURFS[j]
        is_gsig = 1.0 if (_G_GSIGS[j] == q_gsig and q_gsig != "") else 0.0
        a_err = abs(math.log(max(a_hat, 1.0) / max(p["a"], 1.0)))
        mappings = generate_element_mappings(p["cnts"], q_cnts, max_perms=6)
        if not mappings:
            continue

        if p["lcls"] == "hex":
            ga_c = 60.0 if abs(p["gamma"] - 60.0) < 1.5 else 120.0
            c_b_opts = [(a_hat, ga_c, False, 0.0)]
        elif p["lcls"] == "sq":
            c_b_opts = [(a_hat, 90.0, False, 0.0)]
        elif p["lcls"] == "rect":
            b_rat = a_hat * (p["b"] / p["a"])
            b_inv = a_hat * (p["a"] / p["b"])
            c_b_opts = [(b_rat, 90.0, False, 0.0)]
            if abs(b_inv - b_rat) > 0.05:
                c_b_opts.append((b_inv, 90.0, True, 0.02))
        else:
            c_b_opts = [(a_hat * (p["b"] / p["a"]), p["gamma"], False, 0.0)]

        best_c = -1e9
        for mp, grp_frac, chem_sc in mappings[:2]:
            znums_s = np.array([PTABLE.get(mp[el], (20,))[0] for el in s["elems"]], dtype=np.float64)
            for b_c, ga_c, sw, b_pen in c_b_opts:
                if f128 is not None:
                    v1_q, v2_q = scale_surf_vecs(p, s, a_hat, b_c, sw)
                    sim = fast_sim_vec(v1_q, v2_q, s["fc2"], znums_s)
                    z128 = score_sim_128(sim, f128)
                else:
                    z128 = 0.0
                sc = z128 + 0.06 * is_gsig + 0.05 * grp_frac + 0.02 * chem_sc - 0.12 * a_err - 0.08 * b_pen
                if sc > best_c:
                    best_c = sc
        coarse_ranked.append((best_c, j, mappings))

    coarse_ranked.sort(key=lambda x: x[0], reverse=True)
    fine_pool = coarse_ranked[:6]

    # Stage 2: Exact 256x256 fine scoring over top-6 prototypes x all valid perms x image-measured b cands
    best = None
    for _, j, mappings in fine_pool:
        p = _G_PROTOS[j]
        s = _G_SURFS[j]
        is_gsig = 1.0 if (_G_GSIGS[j] == q_gsig and q_gsig != "") else 0.0
        a_err = abs(math.log(max(a_hat, 1.0) / max(p["a"], 1.0)))

        b_opts = []
        if p["lcls"] == "hex":
            ga_c = 60.0 if abs(p["gamma"] - 60.0) < 1.5 else 120.0
            b_opts.append((a_hat, ga_c, False, 0.0))
        elif p["lcls"] == "sq":
            b_opts.append((a_hat, 90.0, False, 0.0))
        elif p["lcls"] == "rect":
            b_rat = a_hat * (p["b"] / p["a"])
            b_opts.append((b_rat, 90.0, False, 0.0))
            for bc in img_cands:
                if abs(bc - b_rat) / max(b_rat, 1.0) <= 0.14 and abs(bc - b_rat) > 0.015:
                    b_opts.append((bc, 90.0, False, abs(math.log(bc / b_rat))))
            b_inv = a_hat * (p["a"] / p["b"])
            if abs(b_inv - b_rat) > 0.05:
                b_opts.append((b_inv, 90.0, True, 0.02))
                for bc in img_cands:
                    if abs(bc - b_inv) / max(b_inv, 1.0) <= 0.14 and abs(bc - b_inv) > 0.015:
                        b_opts.append((bc, 90.0, True, 0.02 + abs(math.log(bc / b_inv))))
            b_opts.sort(key=lambda x: x[3])
            b_opts = b_opts[:6]
        else:
            b_rat = a_hat * (p["b"] / p["a"])
            b_opts.append((b_rat, p["gamma"], False, 0.0))
            for bc in img_cands:
                if abs(bc - b_rat) / max(b_rat, 1.0) <= 0.10 and abs(bc - b_rat) > 0.015:
                    b_opts.append((bc, p["gamma"], False, abs(math.log(bc / b_rat))))
            b_opts.sort(key=lambda x: x[3])
            b_opts = b_opts[:4]

        for mp, grp_frac, chem_sc in mappings:
            znums_s = np.array([PTABLE.get(mp[el], (20,))[0] for el in s["elems"]], dtype=np.float64)
            for b_cand, ga_cand, swap_xy, b_pen in b_opts:
                if f256 is not None:
                    v1_q, v2_q = scale_surf_vecs(p, s, a_hat, b_cand, swap_xy)
                    sim = fast_sim_vec(v1_q, v2_q, s["fc2"], znums_s)
                    z_stem = score_sim_256(sim, f256)
                else:
                    z_stem = 0.0
                score = (
                    z_stem
                    + 0.06 * is_gsig
                    + 0.05 * grp_frac
                    + 0.02 * chem_sc
                    - 0.12 * a_err
                    - 0.08 * b_pen
                )
                if best is None or score > best[0]:
                    best = (score, {
                        "proto_idx": j, "mp": mp,
                        "a": a_hat, "b": b_cand, "gamma": ga_cand,
                        "swap_xy": swap_xy, "z_stem": z_stem,
                        "is_gsig": is_gsig, "grp_frac": grp_frac, "q_rcov": q_rcov,
                    })

    info = best[1]
    p = _G_PROTOS[info["proto_idx"]]

    b_final = info["b"]
    if (not is_blank) and p["lcls"] in ("rect", "obl"):
        b_ref = refine_multiharm_one((_G_IMGS[idx], b_final))
        if abs(b_ref - b_final) <= 0.04:
            b_final = b_ref
    info["b"] = b_final

    s_a = info["a"] / max(p["a"], 0.5)
    s_r = info["q_rcov"] / max(p["rcov_mean"], 0.5)
    c_variants = {}
    for vname, sz in [("unscaled", 1.0), ("scale_a", s_a), ("scale_rcov", s_r), ("blend", 0.5 * s_a + 0.5 * s_r)]:
        sz_cl = float(np.clip(sz, 0.72, 1.38))
        z_off_q = p["z_off_A"] * sz_cl
        z_span_q = float(z_off_q.max() - z_off_q.min()) if len(z_off_q) > 0 else 0.0
        c_q = float(p["vac"] + z_span_q)
        c_variants[vname] = (c_q, z_off_q)

    c_final, z_off_q = c_variants["blend"]
    z_q = (0.5 + z_off_q / max(c_final, 1.0)) % 1.0

    fc3_q = p["fc3"].copy()
    if info["swap_xy"]:
        fc3_q[:, [0, 1]] = fc3_q[:, [1, 0]]
    fc3_q[:, 2] = z_q
    elems_q = [info["mp"][el] for el in p["elems"]]

    return {
        "idx": idx,
        "a": round(info["a"], 2),
        "b": round(b_final, 2),
        "c": round(c_final, 2),
        "alpha": 90.0,
        "beta": 90.0,
        "gamma": round(info["gamma"], 2),
        "elems": elems_q,
        "fc3": fc3_q,
        "z_stem": info["z_stem"],
        "is_gsig": info["is_gsig"],
        "grp_frac": info["grp_frac"],
        "c_variants": {k: round(v[0], 2) for k, v in c_variants.items()},
        "proto_idx": info["proto_idx"],
    }


def make_atoms(a, b, c, al, be, ga, elems, fc3):
    lat = Lattice.from_parameters(a, b, c, al, be, ga)
    return Atoms(lattice_mat=lat.matrix, elements=elems, coords=fc3.tolist(), cartesian=False)


def _eval_sm_batch(chunk):
    matcher_lb = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    matcher_std = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)
    matcher_tgt = StructureMatcher(ltol=0.05, stol=0.1, angle_tol=2)
    out = []
    for pr, tr in chunk:
        try:
            p_at = make_atoms(pr["a"], pr["b"], pr["c"], pr["alpha"], pr["beta"], pr["gamma"], pr["elems"], pr["fc3"])
            t_at = make_atoms(tr["a"], tr["b"], tr["c"], tr["alpha"], tr["beta"], tr["gamma"], tr["elems"], tr["fc3"])
            form_ok = (p_at.composition.reduced_formula == t_at.composition.reduced_formula)
            ps = p_at.pymatgen_converter()
            ts = t_at.pymatgen_converter()
            r_lb = matcher_lb.get_rms_dist(ps, ts)
            lb_rmsd = float(r_lb[0]) if r_lb is not None else None
            std_ok = bool(matcher_std.fit(ps, ts)) if r_lb is not None else False
            tgt_ok = bool(matcher_tgt.fit(ps, ts)) if std_ok else False
            out.append((pr["idx"], form_ok, lb_rmsd, std_ok, tgt_ok, True))
        except Exception:
            out.append((pr["idx"], False, None, False, False, False))
    return out


def compute_oof_a_hat(df, feats):
    oof10 = pickle.load(open(os.path.join(ROOT, "cache/oof_v10.pkl"), "rb"))
    oof11 = pickle.load(open(os.path.join(ROOT, "cache/oof_v11.pkl"), "rb"))
    n = len(df)
    a_raw = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if i in oof10["oof_probs"] and i in oof11["oof_probs"]:
            c10, p10 = oof10["oof_probs"][i]
            c11, p11 = oof11["oof_probs"][i]
            if len(c10) == len(c11):
                p_bl = 0.4 * p10 + 0.6 * p11
                p_bl /= max(p_bl.sum(), 1e-12)
                emae = np.abs(c10[:, None] - c10[None, :]) @ p_bl
                a_raw[i] = float(c10[int(np.argmin(emae))])
            else:
                a_raw[i] = float(0.4 * oof10["oof_ens_emae"][i] + 0.6 * oof11["oof_ens_emae"][i])
        else:
            a_raw[i] = float(0.4 * oof10["oof_direct"][i] + 0.6 * oof11["oof_direct"][i])

    sv10 = {r[0]: r for r in pickle.load(open(os.path.join(ROOT, "cache/fast_stem_v10.pkl"), "rb"))}
    sv11 = {r[0]: r for r in pickle.load(open(os.path.join(ROOT, "cache/fast_stem_v11.pkl"), "rb"))}
    w_z, dz_min, z_min = 8.0, 0.18, 0.68
    for i in range(n):
        r = sv11.get(i) or sv10.get(i)
        if r is None:
            continue
        _, c_vals, c_probs, zm = r
        c_probs = np.asarray(c_probs, dtype=np.float64)
        zm = np.asarray(zm, dtype=np.float64)
        if i in sv10 and i in sv11 and len(sv10[i][1]) == len(sv11[i][1]):
            c_probs = 0.4 * np.asarray(sv10[i][2], dtype=np.float64) + 0.6 * np.asarray(sv11[i][2], dtype=np.float64)
            zm = 0.4 * np.asarray(sv10[i][3], dtype=np.float64) + 0.6 * np.asarray(sv11[i][3], dtype=np.float64)
        if len(c_vals) < 2:
            continue
        z0 = zm[:, 0]
        if float(np.max(z0)) < z_min:
            continue
        z_top = z0[0] if z0[0] > 0 else 0.0
        lp = np.log(np.clip(c_probs, 1e-6, 1.0))
        sc = lp + w_z * np.maximum(z0, 0.0)
        k_best = int(np.argmax(sc))
        if k_best != 0 and (z0[k_best] - z_top) >= dz_min and z0[k_best] >= z_min:
            a_raw[i] = float(c_vals[k_best])

    imgs = [x["bytes"] if isinstance(x, dict) else x for x in df["image"]]
    tasks = [(imgs[i], a_raw[i]) for i in range(n)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        a_wls = np.array(list(ex.map(refine_multiharm_one, tasks, chunksize=32)), dtype=np.float64)
    for i in range(n):
        if feats[i]["blank"]:
            a_wls[i] = a_raw[i]
    return a_wls


def main():
    t0 = time.time()
    print("=== Full 2D Crystal Structure Reconstruction — Strict 5-Fold OOF CV (v1) ===", flush=True)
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

    print("[1/3] Computing exact v10+v11 OOF a_hat + Multi-Harmonic WLS...", flush=True)
    a_hat = compute_oof_a_hat(df, feats)
    a_true = np.array([p["a"] for p in protos])
    print(f"      OOF a_hat: valid MAE={np.mean(np.abs(a_true[~blank] - np.round(a_hat[~blank], 2))):.5f} A, "
          f"all MAE={np.mean(np.abs(a_true - np.round(a_hat, 2))):.5f} A ({time.time()-t0:.1f}s)", flush=True)

    print(f"[2/3] Reconstructing all {n} full 3D crystal structures strictly OOF (coarse 128 -> fine 256, 8 CPUs)...", flush=True)
    t1 = time.time()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    tasks = []
    for tr_idx, va_idx in kf.split(df):
        tr_set = set(int(x) for x in tr_idx)
        for i in va_idx:
            tasks.append((int(i), tr_set))

    with ProcessPoolExecutor(
        max_workers=8,
        initializer=_init_worker,
        initargs=(protos, surfs, feats, gsigs, imgs, questions, a_hat, by_stoich),
    ) as ex:
        res_list = list(ex.map(_reconstruct_one, tasks, chunksize=16))

    preds = [None] * n
    for r in res_list:
        preds[r["idx"]] = r
    print(f"      Reconstructed {n} structures in {time.time()-t1:.1f}s", flush=True)

    pa = np.array([r["a"] for r in preds]); ta = np.array([p["a"] for p in protos])
    pb = np.array([r["b"] for r in preds]); tb = np.array([p["b"] for p in protos])
    pc = np.array([r["c"] for r in preds]); tc = np.array([p["c"] for p in protos])
    pal = np.array([r["alpha"] for r in preds]); tal = np.array([p["alpha"] for p in protos])
    pbe = np.array([r["beta"] for r in preds]); tbe = np.array([p["beta"] for p in protos])
    pga = np.array([r["gamma"] for r in preds]); tga = np.array([p["gamma"] for p in protos])
    zst = np.array([r["z_stem"] for r in preds])

    print("\n=== Lattice Parameter MAEs (5-fold OOF CV, N=3155) ===", flush=True)
    print(f"  a     : all={np.mean(np.abs(ta-pa)):.5f} A | valid={np.mean(np.abs(ta[~blank]-pa[~blank])):.5f} A")
    print(f"  b     : all={np.mean(np.abs(tb-pb)):.5f} A | valid={np.mean(np.abs(tb[~blank]-pb[~blank])):.5f} A")
    print(f"  c     : all={np.mean(np.abs(tc-pc)):.5f} A | valid={np.mean(np.abs(tc[~blank]-pc[~blank])):.5f} A")
    for vn in ["unscaled", "scale_a", "scale_rcov", "blend"]:
        cv = np.array([r["c_variants"][vn] for r in preds])
        print(f"    c ({vn:10s}): MAE={np.mean(np.abs(tc-cv)):.5f} A")
    print(f"  alpha : all={np.mean(np.abs(tal-pal)):.5f} deg")
    print(f"  beta  : all={np.mean(np.abs(tbe-pbe)):.5f} deg")
    print(f"  gamma : all={np.mean(np.abs(tga-pga)):.5f} deg")
    print(f"  Forward-STEM ZNCC (valid): mean={zst[~blank].mean():.4f}, median={np.median(zst[~blank]):.4f}, p10={np.percentile(zst[~blank], 10):.4f}", flush=True)

    print(f"\n[3/3] Evaluating pymatgen StructureMatcher on all {n} OOF structures...", flush=True)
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
    print("\n=== Full-Structure Reconstruction Metrics (5-fold OOF CV, N=3155) ===")
    print(f"  Valid POSCAR rate    : {n_valid_poscar}/{n} ({100*n_valid_poscar/n:.2f}%)")
    print(f"  Exact formula rate   : {n_form}/{n} ({100*n_form/n:.2f}%)")
    print(f"  LB Match (0.3/0.5/10): {len(lb_rmsds)}/{n} ({100*len(lb_rmsds)/n:.2f}%)")
    print(f"  LB RMSD (matched)    : mean={np.mean(lb_rmsds):.5f}, median={np.median(lb_rmsds):.5f}")
    print(f"  Std Match (0.2/0.3/5): {n_std}/{n} ({100*n_std/n:.2f}%)")
    print(f"  Tight Match(.05/.1/2): {n_tgt}/{n} ({100*n_tgt/n:.2f}%)")

    misses = [x[0] for x in sm_res if x[2] is None]
    print(f"\n=== Diagnostics: {len(misses)} LB misses ===")
    miss_lcls = pd.Series([protos[i]["lcls"] for i in misses]).value_counts().to_dict()
    print("  Misses by true lattice class:", miss_lcls)
    print(f"  Misses with z_stem >= 0.90: {sum(1 for i in misses if preds[i]['z_stem'] >= 0.90)}, "
          f"< 0.80: {sum(1 for i in misses if preds[i]['z_stem'] < 0.80)}")
    print(f"  b errors > 0.10 A: {np.sum(np.abs(tb - pb) > 0.10)} (rect: {np.sum((np.abs(tb-pb)>0.10) & np.array([p['lcls']=='rect' for p in protos]))})")
    print(f"  gamma errors > 2.0 deg: {np.sum(np.abs(tga - pga) > 2.0)}")

    pickle.dump({"preds": preds, "sm_res": sm_res}, open(os.path.join(ROOT, "cache/full_struct_v1_oof.pkl"), "wb"))
    print(f"\nTotal runtime: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
