"""Fast vectorized analytic 256x256 STEM simulator + strictly OOF candidate scorer.
Matches jarvis.STEMConv(power_factor=1.7, px_scale=0.05) + gaussian_filter(sigma=1.0)
in ~0.8 ms/call using precomputed Fourier probe+blur kernel and batched D4 ZNCC.
"""
import io
import re
import numpy as np
from PIL import Image
from scipy.interpolate import interp1d
from jarvis.core.lattice import Lattice
from jarvis.core.utils import gaussian, lorentzian2 as lorentzian
from features_v4 import PTABLE

_PX_SCALE = 0.05
_OUT_PX = 256
_VIEW_SIZE = _PX_SCALE * (_OUT_PX - 1)  # 12.75 A

def _build_kernel_fft():
    x = np.fft.fftfreq(_OUT_PX) * _OUT_PX * _PX_SCALE
    r = np.sqrt(x[:, None] ** 2 + x[None, :] ** 2)
    xg = np.linspace(0.0, 2.0, 100)
    prof = gaussian(xg, 0.5) + 0.5 * lorentzian(xg, 0.5)
    prof /= prof.max()
    probe = interp1d(xg, prof, fill_value=0.0, bounds_error=False)(r)
    fx = np.fft.fftfreq(_OUT_PX)
    g_fft = np.exp(-2.0 * (np.pi ** 2) * (fx[:, None] ** 2 + fx[None, :] ** 2))
    return (np.fft.rfft2(probe) * g_fft[:, :_OUT_PX // 2 + 1]).astype(np.complex64)

_KERNEL_FFT = _build_kernel_fft()


def parse_poscar_fast(ans_str):
    lines = [l.strip() for l in ans_str.strip().splitlines() if l.strip()]
    a, b, c = [float(x) for x in lines[0].split()[:3]]
    al, be, ga = [float(x) for x in lines[1].split()[:3]]
    elems, coords = [], []
    for l in lines[2:]:
        l = l.split(". The miller")[0].strip()
        p = l.split()
        if len(p) >= 4:
            elems.append(p[0])
            coords.append([float(p[1]), float(p[2]), float(p[3])])
    coords_arr = np.array(coords, dtype=np.float64)
    fc2 = coords_arr[:, :2] % 1.0 if len(coords_arr) else np.zeros((0, 2), dtype=np.float64)
    return {
        "a": a, "b": b, "c": c, "alpha": al, "beta": be, "gamma": ga,
        "elems": elems, "fc2": fc2,
    }


def parse_query_formula(question):
    m = re.search(r"formula is ([A-Za-z0-9]+)", question)
    if not m:
        return {}
    f = m.group(1)
    pairs = re.findall(r"([A-Z][a-z]?)(\d*)", f)
    counts = {}
    for el, cnt in pairs:
        if el:
            counts[el] = counts.get(el, 0) + (int(cnt) if cnt else 1)
    return counts


def substitute_elements_z(proto_elems, q_counts):
    """Map prototype species to query species matching reduced stoichiometry & Z ordering."""
    if not q_counts or not proto_elems:
        return None
    p_counts = {}
    for el in proto_elems:
        p_counts[el] = p_counts.get(el, 0) + 1
    p_gcd = int(np.gcd.reduce(list(p_counts.values())))
    q_gcd = int(np.gcd.reduce(list(q_counts.values())))
    p_red = {k: v // p_gcd for k, v in p_counts.items()}
    q_red = {k: v // q_gcd for k, v in q_counts.items()}
    if sorted(p_red.values()) != sorted(q_red.values()):
        return None
    p_by_c, q_by_c = {}, {}
    for el, c in p_red.items():
        p_by_c.setdefault(c, []).append(el)
    for el, c in q_red.items():
        q_by_c.setdefault(c, []).append(el)
    mapping = {}
    for c in p_by_c:
        ps = sorted(p_by_c[c], key=lambda e: PTABLE.get(e, (20,))[0], reverse=True)
        qs = sorted(q_by_c[c], key=lambda e: PTABLE.get(e, (20,))[0], reverse=True)
        for pe, qe in zip(ps, qs):
            mapping[pe] = qe
    return np.array([PTABLE.get(mapping[el], (20,))[0] for el in proto_elems], dtype=np.float64)


def fast_sim_256(a, b, gamma_deg, fc2, znums):
    """Vectorized analytic 256x256 STEM simulation (~0.8 ms/call)."""
    if a < 1.0 or b < 1.0 or a > 20.0 or b > 20.0 or len(fc2) == 0:
        return None
    ga = np.radians(gamma_deg)
    v1 = np.array([a, 0.0], dtype=np.float64)
    v2 = np.array([b * np.cos(ga), b * np.sin(ga)], dtype=np.float64)
    if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 1.0:
        return None
    n1 = min(14, int(np.ceil(15.0 / a)) + 2)
    n2 = min(14, int(np.ceil(15.0 / b)) + 2)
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
    pos = pos[m]
    weights = weights[m]
    if len(pos) == 0:
        return None
    apx = pos / _PX_SCALE
    r0 = np.floor(apx[:, 0]).astype(np.int32)
    c0 = np.floor(apx[:, 1]).astype(np.int32)
    dr = apx[:, 0] - r0
    dc = apx[:, 1] - c0
    r1 = (r0 + 1) & 255
    c1 = (c0 + 1) & 255
    r0 = r0 & 255
    c0 = c0 & 255
    arr = np.zeros((_OUT_PX, _OUT_PX), dtype=np.float64)
    np.add.at(arr, (r0, c0), weights * (1.0 - dr) * (1.0 - dc))
    np.add.at(arr, (r1, c0), weights * dr * (1.0 - dc))
    np.add.at(arr, (r0, c1), weights * (1.0 - dr) * dc)
    np.add.at(arr, (r1, c1), weights * dr * dc)
    sim = np.fft.irfft2(np.fft.rfft2(arr) * _KERNEL_FFT, s=(_OUT_PX, _OUT_PX)).astype(np.float32)
    sim -= sim.mean()
    nrm = float(np.linalg.norm(sim))
    if nrm < 1e-6:
        return None
    return sim / nrm


def score_candidates_fast(
    img_bytes, question, q_feat, cand_vals,
    proto_indices, train_poscars, max_protos=8,
):
    """Score each candidate value against top-K OOF prototypes using fast_sim_256.
    Returns (len(cand_vals), 5) array:
      [best_z_d4, mean_top2_z_d4, best_z_same, best_scale_err, n_valid_protos]
    """
    n_c = len(cand_vals)
    out = np.zeros((n_c, 5), dtype=np.float32)
    out[:, :3] = -1.0
    out[:, 3] = 1.0
    if n_c == 0 or q_feat["blank"]:
        return out

    img = np.array(Image.open(io.BytesIO(img_bytes)).convert("L"), dtype=np.float32)
    img -= img.mean()
    nrm = float(np.linalg.norm(img))
    if nrm < 1e-6:
        return out
    img /= nrm

    # Precompute conjugate FFTs of all 8 D4 symmetries of img ONCE!
    # Indices 0..3 preserve row/col axes; 4..7 transpose row<->col.
    imgT = img.T
    img_syms = np.stack([
        img, img[::-1, :], img[:, ::-1], img[::-1, ::-1],
        imgT, imgT[::-1, :], imgT[:, ::-1], imgT[::-1, ::-1],
    ], axis=0)
    img_ffts_conj = np.conj(np.fft.rfft2(img_syms)).astype(np.complex64)

    q_counts = parse_query_formula(question)
    q_Lr = float(q_feat["img_feats"][10])
    q_Lc = float(q_feat["img_feats"][11])

    # Collect valid prototypes (up to max_protos)
    valid_protos = []
    for pidx in proto_indices:
        if len(valid_protos) >= max_protos:
            break
        pos = train_poscars[pidx]
        znums = substitute_elements_z(pos["elems"], q_counts)
        if znums is not None:
            valid_protos.append((pos, znums))

    if not valid_protos:
        return out

    for ci, cval in enumerate(cand_vals):
        z_d4_list = []
        z_same_list = []
        scale_errs = []
        for pos, znums in valid_protos:
            pa, pb, pg = pos["a"], pos["b"], pos["gamma"]
            scale = cval / max(pa, 1.0)
            if scale < 0.68 or scale > 1.48:
                continue
            if abs(pa - pb) > 0.05 and abs(pg - 90.0) < 2.0:
                b_cand = q_Lc if abs(cval - q_Lr) < abs(cval - q_Lc) else q_Lr
                b_new = b_cand if abs(b_cand / max(pb * scale, 1.0) - 1.0) < 0.25 else pb * scale
            else:
                b_new = pb * scale
            sim = fast_sim_256(cval, b_new, pg, pos["fc2"], znums)
            if sim is None:
                continue
            sim_fft = np.fft.rfft2(sim).astype(np.complex64)
            cc = np.fft.irfft2(sim_fft[None, :, :] * img_ffts_conj, s=(_OUT_PX, _OUT_PX))
            max_per_sym = cc.max(axis=(1, 2))
            z_same = float(max_per_sym[:4].max())
            z_d4 = float(max_per_sym.max())
            z_d4_list.append(z_d4)
            z_same_list.append(z_same)
            scale_errs.append(abs(np.log(scale)))
        if z_d4_list:
            z_sorted = sorted(z_d4_list, reverse=True)
            best_i = int(np.argmax(z_d4_list))
            out[ci, 0] = z_sorted[0]
            out[ci, 1] = float(np.mean(z_sorted[:2]))
            out[ci, 2] = max(z_same_list)
            out[ci, 3] = scale_errs[best_i]
            out[ci, 4] = float(len(z_d4_list))
    return out
