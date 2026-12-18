import io
import re
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

# Periodic table: symbol -> (Z, covalent_radius_A, electronegativity, period, group)
PTABLE = {
    'H':  (1,  0.31, 2.20, 1, 1),  'He': (2,  0.28, 0.00, 1, 18),
    'Li': (3,  1.28, 0.98, 2, 1),  'Be': (4,  0.96, 1.57, 2, 2),
    'B':  (5,  0.84, 2.04, 2, 13), 'C':  (6,  0.76, 2.55, 2, 14),
    'N':  (7,  0.71, 3.04, 2, 15), 'O':  (8,  0.66, 3.44, 2, 16),
    'F':  (9,  0.57, 3.98, 2, 17), 'Ne': (10, 0.58, 0.00, 2, 18),
    'Na': (11, 1.66, 0.93, 3, 1),  'Mg': (12, 1.41, 1.31, 3, 2),
    'Al': (13, 1.21, 1.61, 3, 13), 'Si': (14, 1.11, 1.90, 3, 14),
    'P':  (15, 1.07, 2.19, 3, 15), 'S':  (16, 1.05, 2.58, 3, 16),
    'Cl': (17, 1.02, 3.16, 3, 17), 'Ar': (18, 1.06, 0.00, 3, 18),
    'K':  (19, 2.03, 0.82, 4, 1),  'Ca': (20, 1.76, 1.00, 4, 2),
    'Sc': (21, 1.70, 1.36, 4, 3),  'Ti': (22, 1.60, 1.54, 4, 4),
    'V':  (23, 1.53, 1.63, 4, 5),  'Cr': (24, 1.39, 1.66, 4, 6),
    'Mn': (25, 1.39, 1.55, 4, 7),  'Fe': (26, 1.32, 1.83, 4, 8),
    'Co': (27, 1.26, 1.88, 4, 9),  'Ni': (28, 1.24, 1.91, 4, 10),
    'Cu': (29, 1.32, 1.90, 4, 11), 'Zn': (30, 1.22, 1.65, 4, 12),
    'Ga': (31, 1.22, 1.81, 4, 13), 'Ge': (32, 1.20, 2.01, 4, 14),
    'As': (33, 1.19, 2.18, 4, 15), 'Se': (34, 1.20, 2.55, 4, 16),
    'Br': (35, 1.20, 2.96, 4, 17), 'Kr': (36, 1.16, 3.00, 4, 18),
    'Rb': (37, 2.20, 0.82, 5, 1),  'Sr': (38, 1.95, 0.95, 5, 2),
    'Y':  (39, 1.90, 1.22, 5, 3),  'Zr': (40, 1.75, 1.33, 5, 4),
    'Nb': (41, 1.64, 1.60, 5, 5),  'Mo': (42, 1.54, 2.16, 5, 6),
    'Tc': (43, 1.47, 1.90, 5, 7),  'Ru': (44, 1.46, 2.20, 5, 8),
    'Rh': (45, 1.42, 2.28, 5, 9),  'Pd': (46, 1.39, 2.20, 5, 10),
    'Ag': (47, 1.45, 1.93, 5, 11), 'Cd': (48, 1.44, 1.69, 5, 12),
    'In': (49, 1.42, 1.78, 5, 13), 'Sn': (50, 1.39, 1.96, 5, 14),
    'Sb': (51, 1.39, 2.05, 5, 15), 'Te': (52, 1.38, 2.10, 5, 16),
    'I':  (53, 1.39, 2.66, 5, 17), 'Xe': (54, 1.40, 2.60, 5, 18),
    'Cs': (55, 2.44, 0.79, 6, 1),  'Ba': (56, 2.15, 0.89, 6, 2),
    'La': (57, 2.07, 1.10, 6, 3),  'Ce': (58, 2.04, 1.12, 6, 3),
    'Hf': (72, 1.75, 1.30, 6, 4),  'Ta': (73, 1.70, 1.50, 6, 5),
    'W':  (74, 1.62, 2.36, 6, 6),  'Re': (75, 1.51, 1.90, 6, 7),
    'Os': (76, 1.44, 2.20, 6, 8),  'Ir': (77, 1.41, 2.20, 6, 9),
    'Pt': (78, 1.36, 2.28, 6, 10), 'Au': (79, 1.36, 2.54, 6, 11),
    'Hg': (80, 1.32, 2.00, 6, 12), 'Tl': (81, 1.45, 1.62, 6, 13),
    'Pb': (82, 1.46, 2.33, 6, 14), 'Bi': (83, 1.48, 2.02, 6, 15),
    'Po': (84, 1.40, 2.00, 6, 16), 'At': (85, 1.50, 2.20, 6, 17),
}

_R = 3
_yy, _xx = np.mgrid[-_R:_R+1, -_R:_R+1]
_X = np.column_stack([
    np.ones(_xx.size), _xx.ravel(), _yy.ravel(),
    (_xx**2).ravel(), (_xx*_yy).ravel(), (_yy**2).ravel(),
])
_PINV = np.linalg.pinv(_X)
_HANN = np.outer(np.hanning(256), np.hanning(256))
_YY256, _XX256 = np.mgrid[0:256, 0:256]
_RAD256 = np.hypot(_YY256 - 128, _XX256 - 128)
_RAD_INT = np.clip(_RAD256.astype(int), 0, 181)
_PIX_XY = np.column_stack([_XX256.ravel().astype(np.float64), _YY256.ravel().astype(np.float64)])

def parse_formula_from_question(question):
    m = re.search(r'formula is ([A-Za-z0-9]+)\.', question)
    f = m.group(1) if m else ""
    pairs = re.findall(r'([A-Z][a-z]?)(\d*)', f)
    comp = {}
    for el, cnt in pairs:
        if el:
            comp[el] = comp.get(el, 0) + (int(cnt) if cnt else 1)
    return f, comp

def formula_features(question):
    f, comp = parse_formula_from_question(question)
    if not comp:
        return {
            "formula": "", "stoich": "", "heavy_el": "", "anion_el": "",
            "heavy_grp": 0, "anion_grp": 0, "n_atoms": 1.0, "area_est": 10.0,
            "feats": np.zeros(44, dtype=np.float64),
        }
    els = sorted(comp.keys())
    counts = np.array([comp[e] for e in els], dtype=np.float64)
    n_atoms = float(counts.sum())
    n_el = float(len(els))
    stoich = "-".join(str(int(c)) for c in sorted(comp.values()))

    Zs  = np.array([PTABLE.get(e, (30, 1.3, 1.8, 4, 10))[0] for e in els], dtype=np.float64)
    Rs  = np.array([PTABLE.get(e, (30, 1.3, 1.8, 4, 10))[1] for e in els], dtype=np.float64)
    ENs = np.array([PTABLE.get(e, (30, 1.3, 1.8, 4, 10))[2] for e in els], dtype=np.float64)
    Ps  = np.array([PTABLE.get(e, (30, 1.3, 1.8, 4, 10))[3] for e in els], dtype=np.float64)
    Gs  = np.array([PTABLE.get(e, (30, 1.3, 1.8, 4, 10))[4] for e in els], dtype=np.float64)

    w = counts / n_atoms
    Z_mean = float((w * Zs).sum())
    Z_std = float(np.sqrt((w * (Zs - Z_mean)**2).sum()))
    Z_max, Z_min = float(Zs.max()), float(Zs.min())
    Z_sorted = np.sort(Zs)[::-1]
    Z_2nd = float(Z_sorted[1]) if len(Z_sorted) > 1 else Z_max
    Z17_ratio = float((Z_2nd / Z_max) ** 1.7)
    Z17_sum = float((counts * (Zs ** 1.7)).sum())

    r_mean = float((w * Rs).sum())
    r_max, r_min = float(Rs.max()), float(Rs.min())
    r_sum = float((counts * Rs).sum())
    area_est = float((counts * np.pi * (Rs ** 2)).sum())

    en_mean = float((w * ENs).sum())
    en_std = float(np.sqrt((w * (ENs - en_mean)**2).sum()))
    en_diff = float(ENs.max() - ENs.min())
    p_mean = float((w * Ps).sum())
    p_max = float(Ps.max())

    # Identify cation (lowest EN) and anion (highest EN) and heaviest element
    i_heavy = int(np.argmax(Zs))
    i_anion = int(np.argmax(ENs))
    i_cation = int(np.argmin(ENs))
    heavy_el = els[i_heavy]
    anion_el = els[i_anion]
    heavy_grp = int(Gs[i_heavy])
    anion_grp = int(Gs[i_anion])
    cation_grp = int(Gs[i_cation])
    cation_per = float(Ps[i_cation])
    anion_per = float(Ps[i_anion])
    cation_r = float(Rs[i_cation])
    anion_r = float(Rs[i_anion])

    n_chal = float(sum(comp[e] for e in els if e in ('O', 'S', 'Se', 'Te')))
    n_hal  = float(sum(comp[e] for e in els if e in ('F', 'Cl', 'Br', 'I')))
    n_pnic = float(sum(comp[e] for e in els if e in ('N', 'P', 'As', 'Sb', 'Bi')))
    n_tm   = float(sum(comp[e] for e, g in zip(els, Gs) if 3 <= g <= 12))
    n_alk  = float(sum(comp[e] for e, g in zip(els, Gs) if g in (1, 2) and e != 'H'))
    n_post_tm = float(sum(comp[e] for e in els if e in ('Zn','Cd','Hg','Ga','In','Tl','Ge','Sn','Pb','As','Sb','Bi')))
    n_grp4 = float(sum(comp[e] for e in els if e in ('Ti', 'Zr', 'Hf')))
    n_grp5 = float(sum(comp[e] for e in els if e in ('V', 'Nb', 'Ta')))
    n_grp6 = float(sum(comp[e] for e in els if e in ('Cr', 'Mo', 'W')))
    n_h    = float(comp.get('H', 0))
    n_c    = float(comp.get('C', 0))
    n_o    = float(comp.get('O', 0))
    n_s    = float(comp.get('S', 0))
    n_se   = float(comp.get('Se', 0))
    n_te   = float(comp.get('Te', 0))
    is_chalcohalide = float(n_chal > 0 and n_hal > 0)
    is_oxyhalide = float(n_o > 0 and n_hal > 0)

    feats = np.array([
        n_el, n_atoms, float(counts.max()), float(counts.min()),
        Z_mean, Z_std, Z_max, Z_min, Z17_ratio, Z17_sum,
        r_mean, r_max, r_min, r_sum, area_est,
        en_mean, en_std, en_diff, p_mean, p_max,
        n_chal, n_hal, n_pnic, n_tm, n_alk, n_post_tm,
        n_grp4, n_grp5, n_grp6, n_h, n_c, n_o, n_s, n_se, n_te,
        is_chalcohalide, is_oxyhalide,
        float(heavy_grp), float(anion_grp), float(cation_grp),
        cation_per, anion_per, cation_r, anion_r,
    ], dtype=np.float64)
    return {
        "formula": f, "stoich": stoich, "heavy_el": heavy_el, "anion_el": anion_el,
        "heavy_grp": heavy_grp, "anion_grp": anion_grp,
        "n_atoms": n_atoms, "area_est": area_est, "feats": feats,
    }

def subpixel_quad7(z, y, x):
    H, W = z.shape
    if y < _R or y >= H - _R or x < _R or x >= W - _R:
        return 0.0, 0.0
    patch = z[y-_R:y+_R+1, x-_R:x+_R+1].ravel()
    c = _PINV @ patch
    a, b, d = 2.0 * c[3], c[4], 2.0 * c[5]
    det = a * d - b * b
    if det <= 1e-12 or a >= 0 or d >= 0:
        return 0.0, 0.0
    dx = -(d * c[1] - b * c[2]) / det
    dy = -(-b * c[1] + a * c[2]) / det
    if abs(dx) > 1.5 or abs(dy) > 1.5:
        return 0.0, 0.0
    return float(dx), float(dy)

def zncc_map(img, max_lag=225):
    H, W = img.shape
    P = 512
    M = np.ones((H, W), dtype=np.float64)
    I = img.astype(np.float64)
    I2 = I * I
    FI = np.fft.rfft2(I, s=(P, P))
    FI2 = np.fft.rfft2(I2, s=(P, P))
    FM = np.fft.rfft2(M, s=(P, P))
    def corr(FA, FB):
        return np.fft.fftshift(np.fft.irfft2(FA * np.conj(FB), s=(P, P)))
    cross = corr(FI, FI)
    s1 = corr(FI, FM); s2 = corr(FM, FI)
    q1 = corr(FI2, FM); q2 = corr(FM, FI2)
    n = corr(FM, FM)
    C = P // 2
    sl = slice(C - max_lag, C + max_lag + 1)
    cross, s1, s2, q1, q2, n = cross[sl, sl], s1[sl, sl], s2[sl, sl], q1[sl, sl], q2[sl, sl], n[sl, sl]
    valid = n >= 350.0
    num = cross - (s1 * s2) / np.maximum(n, 1.0)
    v1 = np.maximum(q1 - (s1 * s1) / np.maximum(n, 1.0), 1e-12)
    v2 = np.maximum(q2 - (s2 * s2) / np.maximum(n, 1.0), 1e-12)
    z = np.where(valid, num / np.sqrt(v1 * v2), -1.0)
    return z, n

def bilin(arr, y, x):
    H, W = arr.shape
    if y < 0 or y >= H - 1 or x < 0 or x >= W - 1:
        return -1.0
    y0, x0 = int(np.floor(y)), int(np.floor(x))
    fy, fx = y - y0, x - x0
    return float(
        arr[y0, x0] * (1 - fy) * (1 - fx)
        + arr[y0 + 1, x0] * fy * (1 - fx)
        + arr[y0, x0 + 1] * (1 - fy) * fx
        + arr[y0 + 1, x0 + 1] * fy * fx
    )

def gauss_reduce_2d(u, v):
    u = np.array(u, dtype=np.float64)
    v = np.array(v, dtype=np.float64)
    for _ in range(20):
        if np.dot(u, u) > np.dot(v, v):
            u, v = v, u
        uu = np.dot(u, u)
        if uu < 1e-9:
            break
        mu = np.round(np.dot(u, v) / uu)
        if mu == 0:
            break
        v = v - mu * u
    if u[0] < -1e-9 or (abs(u[0]) <= 1e-9 and u[1] < 0):
        u = -u
    if u[0] * v[1] - u[1] * v[0] < 0:
        v = -v
    return u, v

def fit_lattice_from_peaks(peaks_xy, peaks_z, peaks_n, z_thresh):
    sel = peaks_z >= z_thresh
    if sel.sum() < 2:
        return None
    xy = peaks_xy[sel]; zz = peaks_z[sel]; nn = peaks_n[sel]
    rads = np.hypot(xy[:, 0], xy[:, 1])
    order = np.argsort(rads)
    xy, zz, nn, rads = xy[order], zz[order], nn[order], rads[order]
    u = xy[0]
    v = None
    for k in range(1, len(xy)):
        cand = xy[k]
        cross = abs(u[0] * cand[1] - u[1] * cand[0])
        if cross / (rads[0] * rads[k] + 1e-9) > 0.22:
            v = cand
            break
    if v is None:
        proj = (xy @ u) / (np.dot(u, u) + 1e-9)
        m = np.round(proj)
        pred = m[:, None] * u[None, :]
        err = np.hypot(xy[:, 0] - pred[:, 0], xy[:, 1] - pred[:, 1])
        inl = (err < 2.5) & (np.abs(m) >= 1)
        if inl.sum() >= 1:
            w = np.sqrt(nn[inl] * (zz[inl] ** 2))
            u_new = ((m[inl] * w)[:, None] * (xy[inl] * w[:, None])).sum(axis=0) / ((m[inl] * w) ** 2).sum()
            return u_new, np.array([0.0, 0.0]), True
        return u, np.array([0.0, 0.0]), True

    u, v = gauss_reduce_2d(u, v)
    for _ in range(3):
        B = np.vstack([u, v])
        try:
            B_inv = np.linalg.inv(B)
        except np.linalg.LinAlgError:
            break
        sel_all = peaks_z >= max(0.25, z_thresh - 0.05)
        xy_a = peaks_xy[sel_all]; zz_a = peaks_z[sel_all]; nn_a = peaks_n[sel_all]
        mn = np.round(xy_a @ B_inv)
        pred = mn @ B
        err = np.hypot(xy_a[:, 0] - pred[:, 0], xy_a[:, 1] - pred[:, 1])
        inl = (err < 2.5) & ((np.abs(mn[:, 0]) + np.abs(mn[:, 1])) >= 1)
        if inl.sum() < 2 or np.linalg.matrix_rank(mn[inl]) < 2:
            break
        w = np.sqrt(nn_a[inl] * (zz_a[inl] ** 2))
        B_new, _, _, _ = np.linalg.lstsq(mn[inl] * w[:, None], xy_a[inl] * w[:, None], rcond=None)
        u, v = gauss_reduce_2d(B_new[0], B_new[1])
    return u, v, False

def fft_snr_map(img):
    x = (img - img.mean()) * _HANN
    F = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(x))))
    bg_m = np.zeros(182, dtype=np.float64)
    bg_s = np.ones(182, dtype=np.float64)
    for r in range(182):
        vals = F[_RAD_INT == r]
        if vals.size > 4:
            bg_m[r] = np.median(vals)
            bg_s[r] = max(float(np.std(vals)), 0.05)
    snr = (F - bg_m[_RAD_INT]) / bg_s[_RAD_INT]
    P2 = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    lf = float(P2[(_RAD256 > 2) & (_RAD256 < 40)].sum() / (P2[_RAD256 > 2].sum() + 1e-12))
    return snr, lf


def fold_patch_16(img, v0_px, v1_px):
    """Fold 256x256 image onto a 16x16 grid modulo (v0_px, v1_px).
    Axis 0 corresponds to v0_px, axis 1 to v1_px. Normalized to zero mean, unit L2 norm.
    """
    B = np.vstack([v0_px, v1_px])
    if abs(np.linalg.det(B)) < 64.0:
        return np.zeros((16, 16), dtype=np.float32)
    B_inv = np.linalg.inv(B)
    frac = _PIX_XY @ B_inv
    f0 = np.mod(frac[:, 0], 1.0)
    f1 = np.mod(frac[:, 1], 1.0)
    i0 = np.minimum((f0 * 16).astype(np.int32), 15)
    i1 = np.minimum((f1 * 16).astype(np.int32), 15)
    idx = i0 * 16 + i1
    sums = np.bincount(idx, weights=img.ravel(), minlength=256)
    cnts = np.bincount(idx, minlength=256)
    patch = (sums / np.maximum(cnts, 1)).reshape(16, 16).astype(np.float32)
    patch -= patch.mean()
    nrm = float(np.linalg.norm(patch))
    if nrm > 1e-6:
        patch /= nrm
    return patch

def image_descriptor_48(img):
    im_n = (img - img.mean()) / (img.std() + 1e-9)
    hist = np.histogram(im_n, bins=np.linspace(-2.5, 3.5, 17))[0].astype(np.float32)
    hist /= (hist.sum() + 1e-9)
    F = np.abs(np.fft.fftshift(np.fft.fft2(im_n)))
    rad_prof = np.array([F[(_RAD256 >= r) & (_RAD256 < r + 2)].mean() for r in range(2, 66, 2)], dtype=np.float32)
    rad_prof /= (np.linalg.norm(rad_prof) + 1e-9)
    return np.concatenate([hist, rad_prof]).astype(np.float32)

def fold_unit_cell_features(img, u_px, v_px, is_1d):
    """Fold 256x256 image onto 16x16 unit-cell grid modulo (u_px, v_px) and also 2x1, 1x2, 2x2 supercells."""
    if is_1d:
        return np.zeros(16, dtype=np.float64)
    B = np.vstack([u_px, v_px])  # (2, 2) in pixels
    if abs(np.linalg.det(B)) < 100.0:
        return np.zeros(16, dtype=np.float64)
    B_inv = np.linalg.inv(B)
    frac = _PIX_XY @ B_inv  # (65536, 2)
    I_flat = img.ravel()
    I_var = float(np.var(I_flat)) + 1e-9

    def fold_residual(mu, mv, G=16):
        f0 = np.mod(frac[:, 0] / mu, 1.0)
        f1 = np.mod(frac[:, 1] / mv, 1.0)
        b0 = np.clip((f0 * G).astype(np.int32), 0, G - 1)
        b1 = np.clip((f1 * G).astype(np.int32), 0, G - 1)
        idx = b0 * G + b1
        sums = np.bincount(idx, weights=I_flat, minlength=G * G)
        cnts = np.bincount(idx, minlength=G * G)
        tpl = sums / np.maximum(cnts, 1.0)
        recon = tpl[idx]
        res = float(np.mean((I_flat - recon) ** 2) / I_var)
        return res, tpl.reshape(G, G)

    r11, tpl11 = fold_residual(1, 1, G=16)
    r21, _     = fold_residual(2, 1, G=24)
    r12, _     = fold_residual(1, 2, G=24)
    r22, _     = fold_residual(2, 2, G=32)

    # Align tpl11 so brightest pixel is at (0, 0)
    mi, mj = np.unravel_index(np.argmax(tpl11), tpl11.shape)
    t = np.roll(np.roll(tpl11, -mi, axis=0), -mj, axis=1)
    t = (t - t.min()) / (t.max() - t.min() + 1e-9)

    # Sample key Wyckoff fractional positions!
    v_half_u = float(t[8, 0])          # (0.5, 0)
    v_half_v = float(t[0, 8])          # (0, 0.5)
    v_center = float(t[8, 8])          # (0.5, 0.5) -> huge for centered / checkerboard!
    v_hex1   = float(t[5, 11])         # ~(1/3, 2/3)
    v_hex2   = float(t[11, 5])         # ~(2/3, 1/3)
    v_q1     = float(t[4, 4])          # (0.25, 0.25)

    # Count distinct peaks in folded unit cell (with circular padding)
    t_pad = np.pad(t, 2, mode='wrap')
    lm = (t_pad == maximum_filter(t_pad, size=5))[2:-2, 2:-2] & (t > 0.25)
    pvals = np.sort(t[lm])[::-1]
    n_peaks = float(len(pvals))
    p2_ratio = float(pvals[1] / (pvals[0] + 1e-9)) if len(pvals) >= 2 else 0.0
    p3_ratio = float(pvals[2] / (pvals[0] + 1e-9)) if len(pvals) >= 3 else 0.0

    # Symmetry of folded unit cell
    sym_inv = float(np.mean(np.abs(t - np.roll(np.roll(t[::-1, ::-1], 1, axis=0), 1, axis=1))))
    sym_tr  = float(np.mean(np.abs(t - t.T)))

    return np.array([
        r11, r21, r12, r22,
        r11 - r21, r11 - r12, r11 - r22,
        v_half_u, v_half_v, v_center, v_hex1, v_hex2, v_q1,
        n_peaks, p2_ratio, p3_ratio,
    ], dtype=np.float64)

def extract_sample(img_bytes, question, px_scale=0.05):
    ff = formula_features(question)
    img = np.array(Image.open(io.BytesIO(img_bytes)), dtype=np.float64)
    std = float(img.std())
    snr_map, lf_frac = fft_snr_map(img)

    if std < 8.0 or lf_frac < 0.75:
        return {
            "blank": True, "formula_info": ff, "lat_type": 0,
            "img_feats": np.zeros(54, dtype=np.float64),
            "cands": [], "is_1d": False,
            "tpl": np.zeros(48, dtype=np.float32),
            "patch_uv": np.zeros((16, 16), dtype=np.float32),
            "patch_rc": np.zeros((16, 16), dtype=np.float32),
            "basis_px": None,
        }

    max_lag = 225
    C = max_lag
    z, n = zncc_map(img, max_lag=max_lag)

    def z_peak_near(vx, vy, rad=4):
        px_x = int(round(vx / px_scale))
        px_y = int(round(vy / px_scale))
        if abs(px_x) >= max_lag - rad or abs(px_y) >= max_lag - rad:
            return -1.0
        sub = z[C+px_y-rad:C+px_y+rad+1, C+px_x-rad:C+px_x+rad+1]
        return float(sub.max())

    lm = (z == maximum_filter(z, size=13)) & (z > 0.20)
    ys, xs = np.where(lm)
    pts_xy, pts_z, pts_n = [], [], []
    for y, x in zip(ys, xs):
        dy0, dx0 = y - C, x - C
        if dy0 * dy0 + dx0 * dx0 < 22 * 22:
            continue
        ddx, ddy = subpixel_quad7(z, y, x)
        pts_xy.append((dx0 + ddx, dy0 + ddy))
        pts_z.append(float(z[y, x]))
        pts_n.append(float(n[y, x]))

    if len(pts_xy) < 2:
        return {
            "blank": True, "formula_info": ff, "lat_type": 0,
            "img_feats": np.zeros(54, dtype=np.float64),
            "cands": [], "is_1d": False,
            "tpl": np.zeros(48, dtype=np.float32),
            "patch_uv": np.zeros((16, 16), dtype=np.float32),
            "patch_rc": np.zeros((16, 16), dtype=np.float32),
            "basis_px": None,
        }

    peaks_xy = np.array(pts_xy, dtype=np.float64)
    peaks_z = np.array(pts_z, dtype=np.float64)
    peaks_n = np.array(pts_n, dtype=np.float64)

    # FIXED: compute z_max on high-overlap core peaks so noisy edge peaks don't hijack primary basis!
    core = peaks_n >= 15000
    if not core.any():
        core = peaks_n >= 3000
    z_max = float(peaks_z[core].max()) if core.any() else float(peaks_z.max())

    primary = None
    for frac in [0.96, 0.92, 0.88, 0.82, 0.72, 0.55]:
        res = fit_lattice_from_peaks(peaks_xy, peaks_z, peaks_n, max(0.25, z_max * frac))
        if res is not None:
            if not res[2]:
                primary = res
                break
            elif primary is None:
                primary = res

    sub_basis = fit_lattice_from_peaks(peaks_xy, peaks_z, peaks_n, max(0.25, z_max * 0.60))

    u_px, v_px, is_1d = primary
    u = u_px * px_scale
    v = v_px * px_scale
    lu = float(np.hypot(u[0], u[1]))
    lv = float(np.hypot(v[0], v[1])) if not is_1d else lu

    if not is_1d:
        cos_g = np.clip(np.dot(u, v) / (lu * lv + 1e-12), -1.0, 1.0)
        gamma_uv = float(np.degrees(np.arccos(cos_g)))
        area_prim = float(abs(u[0] * v[1] - u[1] * v[0]))
    else:
        gamma_uv = 90.0
        area_prim = lu * lu

    # Folded real-space unit cell features!
    fold_feats = fold_unit_cell_features(img, u_px, v_px, is_1d)

    vec_row, vec_col = None, None
    best_row, best_col = 1e9, 1e9
    if not is_1d:
        for m in range(-4, 5):
            for k in range(-4, 5):
                if m == 0 and k == 0:
                    continue
                vec = m * u + k * v
                L = float(np.hypot(vec[0], vec[1]))
                if L < 1.8 or L > 12.0:
                    continue
                ang_from_x = np.degrees(np.arctan2(abs(vec[1]), abs(vec[0])))
                if ang_from_x > 86.0 and L < best_row:
                    best_row = L; vec_row = vec
                if ang_from_x < 4.0 and L < best_col:
                    best_col = L; vec_col = vec
    else:
        vec_row = u; best_row = lu
        vec_col = u; best_col = lu

    if vec_row is None:
        vec_row = u; best_row = lu
    if vec_col is None:
        vec_col = v if not is_1d else u; best_col = lv

    L_row = float(np.hypot(vec_row[0], vec_row[1]))
    L_col = float(np.hypot(vec_col[0], vec_col[1]))
    L_max_rc = max(L_row, L_col)
    L_min_rc = min(L_row, L_col)

    fft_half_1, fft_half_2, fft_half_12 = 0.0, 0.0, 0.0
    if not is_1d and area_prim > 1.0:
        B_mat = np.vstack([u, v])
        G = np.linalg.inv(B_mat).T
        def fsnr(h, k):
            g = h * G[0] + k * G[1]
            cx = 128.0 + g[0] * 256.0 * px_scale
            cy = 128.0 + g[1] * 256.0 * px_scale
            if 2 <= cx <= 253 and 2 <= cy <= 253:
                return bilin(snr_map, cy, cx)
            return 0.0
        fft_half_1 = max(fsnr(0.5, 0), fsnr(-0.5, 0), fsnr(1.5, 0))
        fft_half_2 = max(fsnr(0, 0.5), fsnr(0, -0.5), fsnr(0, 1.5))
        fft_half_12 = max(fsnr(0.5, 0.5), fsnr(0.5, -0.5))

    def axis_fft_snr(L, axis):
        b = 12.8 / max(L, 0.5)
        if axis == 'row':
            fh = bilin(snr_map, 128.0 + 0.5*b, 128.0) if 2 < 0.5*b < 120 else 0.0
            f15 = bilin(snr_map, 128.0 + 1.5*b, 128.0) if 2 < 1.5*b < 120 else 0.0
        else:
            fh = bilin(snr_map, 128.0, 128.0 + 0.5*b) if 2 < 0.5*b < 120 else 0.0
            f15 = bilin(snr_map, 128.0, 128.0 + 1.5*b) if 2 < 1.5*b < 120 else 0.0
        return max(fh, f15)

    fft_row_h = axis_fft_snr(L_row, 'row')
    fft_col_h = axis_fft_snr(L_col, 'col')

    z_row = z_peak_near(vec_row[0], vec_row[1])
    z_col = z_peak_near(vec_col[0], vec_col[1])
    z_2row = z_peak_near(2*vec_row[0], 2*vec_row[1])
    z_2col = z_peak_near(2*vec_col[0], 2*vec_col[1])
    z_hrow = z_peak_near(0.5*vec_row[0], 0.5*vec_row[1])
    z_hcol = z_peak_near(0.5*vec_col[0], 0.5*vec_col[1])
    z_u = z_peak_near(u[0], u[1])
    z_v = z_peak_near(v[0], v[1]) if not is_1d else z_u
    z_2u = z_peak_near(2*u[0], 2*u[1])
    z_2v = z_peak_near(2*v[0], 2*v[1]) if not is_1d else z_2u

    ang_u_row = float(abs(90.0 - np.degrees(np.arctan2(abs(u[1]), abs(u[0])))))
    ang_v_row = float(abs(90.0 - np.degrees(np.arctan2(abs(v[1]), abs(v[0]))))) if not is_1d else 90.0
    is_hex = float(abs(lu - lv) / max(lu, 1e-6) < 0.03 and (abs(gamma_uv - 60.0) < 3.5 or abs(gamma_uv - 120.0) < 3.5))
    is_sq  = float(abs(lu - lv) / max(lu, 1e-6) < 0.03 and abs(gamma_uv - 90.0) < 3.0)
    is_rect = float(abs(lu - lv) / max(lu, 1e-6) >= 0.03 and abs(gamma_uv - 90.0) < 3.0)
    is_crect = float(abs(lu - lv) / max(lu, 1e-6) < 0.03 and not is_hex and not is_sq)
    # Deviation from exact 120/60 or 90 deg
    dev_hex = min(abs(gamma_uv - 60.0), abs(gamma_uv - 120.0))
    dev_90  = abs(gamma_uv - 90.0)

    img_feats = np.concatenate([
        np.array([
            std, lf_frac, z_max, float(is_1d), float(len(pts_xy)),
            lu, lv, lu / (lv + 1e-9), gamma_uv, area_prim,
            L_row, L_col, L_row / (L_col + 1e-9), L_row - L_col, L_row * L_col,
            ang_u_row, ang_v_row, is_hex, is_sq, is_rect, is_crect,
            dev_hex, dev_90,
            z_row, z_col, z_2row, z_2col, z_2row - z_row, z_2col - z_col,
            z_hrow, z_hcol, z_u, z_v, z_2u - z_u, z_2v - z_v,
            fft_half_1, fft_half_2, fft_half_12,
        ], dtype=np.float64),
        fold_feats,
    ])  # 38 + 16 = 54 features

    raw_cands = [
        (0, L_row, vec_row),
        (1, L_col, vec_col),
        (2, lu, u),
        (3, lv, v if not is_1d else u),
        (4, float(np.hypot(*(u + v))), u + v),
        (5, float(np.hypot(*(u - v))), u - v),
        (6, 2.0 * L_row, 2.0 * vec_row),
        (7, 2.0 * L_col, 2.0 * vec_col),
        (8, 2.0 * lu, 2.0 * u),
        (9, 2.0 * lv, 2.0 * v if not is_1d else 2.0 * u),
        (10, 0.5 * L_row, 0.5 * vec_row),
        (11, 0.5 * L_col, 0.5 * vec_col),
        (12, L_row * np.sqrt(2.0), None),
        (13, L_row / np.sqrt(2.0), None),
        (14, lu * np.sqrt(3.0), None),
        (15, lu / np.sqrt(3.0), None),
        (16, 2.0 * float(np.hypot(*(u + v))), 2.0 * (u + v)),
        (17, 2.0 * float(np.hypot(*(u - v))), 2.0 * (u - v)),
    ]
    if sub_basis is not None:
        su, sv, _ = sub_basis
        su, sv = su * px_scale, sv * px_scale
        raw_cands.append((18, float(np.hypot(*su)), su))
        raw_cands.append((19, float(np.hypot(*sv)), sv))
    raw_cands.append((20, L_row / 3.0, vec_row / 3.0))
    raw_cands.append((21, 4.0 * L_row, 4.0 * vec_row))
    raw_cands.append((22, L_col * np.sqrt(2.0), None))
    raw_cands.append((23, L_col / np.sqrt(2.0), None))

    vals_all = [c[1] for c in raw_cands if 2.0 <= c[1] <= 11.5]
    cands = []
    for slot_id, val, vec in raw_cands:
        if val < 2.0 or val > 11.5:
            continue
        if vec is not None:
            cz = z_peak_near(vec[0], vec[1])
            cz2 = z_peak_near(2*vec[0], 2*vec[1])
            czh = z_peak_near(0.5*vec[0], 0.5*vec[1])
            ang_row = float(abs(90.0 - np.degrees(np.arctan2(abs(vec[1]), abs(vec[0])))))
            ang_col = float(np.degrees(np.arctan2(abs(vec[1]), abs(vec[0]))))
        else:
            cz, cz2, czh, ang_row, ang_col = -1.0, -1.0, -1.0, 45.0, 45.0
        n_agree = sum(1 for vv in vals_all if abs(vv - val) < 0.025)
        area_est = max(ff["area_est"], 1.0)
        is_max_rc = float(abs(val - L_max_rc) < 0.02)
        is_min_rc = float(abs(val - L_min_rc) < 0.02)
        c_feats = np.array([
            float(slot_id), val,
            val / (L_row + 1e-9), val / (L_col + 1e-9), val / (lu + 1e-9), val / (lv + 1e-9),
            val / (L_max_rc + 1e-9), val / (L_min_rc + 1e-9), is_max_rc, is_min_rc,
            val - L_row, val - L_col,
            (val * val) / area_est, (val * L_col) / area_est, (val * L_row) / area_est,
            (val * val) / max(ff["n_atoms"], 1.0),
            cz, cz2, czh, cz2 - cz, cz - czh, cz - z_max,
            ang_row, ang_col, float(ang_row < 4.0), float(ang_col < 4.0),
            float(n_agree), fft_row_h if slot_id in (0, 6) else (fft_col_h if slot_id in (1, 7) else 0.0),
        ], dtype=np.float64)
        cands.append({"slot": slot_id, "val": val, "c_feats": c_feats})

    lat_type = int(1*is_hex + 2*is_sq + 3*is_rect + 4*is_crect)
    tpl = image_descriptor_48(img)
    if not is_1d:
        patch_uv = fold_patch_16(img, u_px, v_px)
        patch_rc = fold_patch_16(img, vec_row / px_scale, vec_col / px_scale)
        basis_px = (u_px.astype(np.float32), v_px.astype(np.float32),
                    (vec_row / px_scale).astype(np.float32), (vec_col / px_scale).astype(np.float32))
    else:
        patch_uv = np.zeros((16, 16), dtype=np.float32)
        patch_rc = np.zeros((16, 16), dtype=np.float32)
        basis_px = None
    return {
        "blank": False, "formula_info": ff, "lat_type": lat_type,
        "img_feats": img_feats, "cands": cands, "is_1d": is_1d,
        "tpl": tpl, "patch_uv": patch_uv, "patch_rc": patch_rc, "basis_px": basis_px,
    }
