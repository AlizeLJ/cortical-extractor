"""Python port of CorticalExtract (Dupej et al. 2017, AJPA 164:868-876).

Two modes:
  * mode="legacy"  -> reproduces the original C# algorithm, quirks included.
  * mode="robust"  -> same method, with fixes for scans that contain several
                      bones side by side (dry bones on a tray), coarse pixels,
                      and slices without bone.

All coordinates are voxel indices (x, y, z) as in the original batch CSV.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

DELTA = 0.25

FORMATS = {
    "u16": "<u2",
    "u16b": ">u2",
    "i16": "<i2",
    "i16b": ">i2",
    "f32": "<f4",
    "f32b": ">f4",
}


# --------------------------------------------------------------------------
# Batch file
# --------------------------------------------------------------------------
@dataclass
class Setup:
    raw: str
    width: int
    height: int
    slices: int
    fmt: str
    vox: tuple
    offset: float
    lm0: np.ndarray  # proximal
    lm1: np.ndarray  # distal
    lmd: np.ndarray  # orientation
    out_thickness: str
    out_axis: str
    out_ca: str

    @property
    def name(self) -> str:
        for f, suf in ((self.out_thickness, "_thickness.csv"), (self.out_axis, "_axis.csv"),
                       (self.out_ca, "_CA.csv")):
            if f and f.lower().endswith(suf.lower()):
                return f[: -len(suf)]
        return Path(self.out_thickness or self.raw).stem


def _num(s: str) -> float:
    # accept both "1.5527" and "1,5527" (only when ; is the field separator)
    return float(s.strip().replace(",", "."))


def parse_batch(path: str | Path) -> list[Setup]:
    """Read the batch CSV. Accepts ',' or ';' separators, CRLF, a header line,
    and any 8-bit encoding."""
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        sep = ";" if line.count(";") >= 20 else ","
        p = [x.strip().strip('"') for x in line.split(sep)]
        if len(p) < 18:
            continue
        try:
            nums = [_num(x) for x in p[1:4]] + [_num(x) for x in p[5:18]]
        except ValueError:
            continue  # header line
        p += [""] * (21 - len(p))
        out.append(Setup(
            raw=p[0], width=int(nums[0]), height=int(nums[1]), slices=int(nums[2]),
            fmt=p[4].lower(), vox=(nums[3], nums[4], nums[5]), offset=nums[6],
            lm0=np.array(nums[7:10]), lm1=np.array(nums[10:13]), lmd=np.array(nums[13:16]),
            out_thickness=p[18], out_axis=p[19], out_ca=p[20],
        ))
    return out


def check_setup(s: Setup, base: Path) -> list[str]:
    """Return a list of problems (empty = OK)."""
    problems = []
    f = base / s.raw
    if s.fmt not in FORMATS:
        problems.append(f"unknown format “{s.fmt}” (u16, u16b, i16, i16b, f32, f32b)")
    if not f.exists():
        problems.append(f"file not found: {f}")
    elif s.fmt in FORMATS:
        expected = s.width * s.height * s.slices * np.dtype(FORMATS[s.fmt]).itemsize
        size = f.stat().st_size
        if size != expected:
            problems.append(
                f".raw size = {size} bytes, expected {expected} "
                f"({s.width}×{s.height}×{s.slices}×{np.dtype(FORMATS[s.fmt]).itemsize}) : "
                "check dimensions, number of slices or format")
    if not problems:
        sugg = suggest_offset(s, base)
        if sugg is not None and abs(sugg - s.offset) > 150:
            problems.append(
                f"suspicious offset: air would be {(-1000 - sugg + s.offset):.0f} HU with offset {s.offset:g}; "
                f"likely offset = {sugg:g}")
    for nm, lm in (("proximal", s.lm0), ("distal", s.lm1), ("orientation", s.lmd)):
        if not (0 <= lm[0] < s.width and 0 <= lm[1] < s.height and 0 <= lm[2] < s.slices):
            problems.append(f"{nm} landmark {lm.tolist()} outside the volume")
    if np.allclose(s.lm0, s.lm1):
        problems.append("proximal and distal landmarks are identical")
    return problems


def suggest_offset(s: Setup, base: Path):
    """Offset that puts air (the most frequent value inside the field of view)
    at -1000 HU, rounded to a common value when close. None if undecidable."""
    try:
        mm = np.memmap(Path(base) / s.raw, dtype=FORMATS[s.fmt], mode="r",
                       shape=(s.slices, s.height, s.width))
        z = int(np.clip(round((s.lm0[2] + s.lm1[2]) / 2), 0, s.slices - 1))
        a = np.asarray(mm[z]).astype(np.float64).ravel()
    except Exception:
        return None
    a = a[a > a.min()]  # drop out-of-field padding
    if a.size < 1000:
        return None
    vals, counts = np.unique(np.round(a), return_counts=True)
    air = vals[np.argmax(counts)]
    off = -1000.0 - air
    for common in (-1000, -1024, 0, 1024, -32768, -33792, -31744):
        if abs(off - common) <= 100:
            return float(common)
    return float(round(off))


# --------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------
@dataclass
class Params:
    mode: str = "robust"            # "legacy" or "robust"
    median_radius: int = 1
    prior_threshold: float = 525.0  # HU
    axis_threshold: float = 400.0   # HU, for cross-section centroids
    axis_detection: str = "gaussian"  # landmarks | centroids | linear | gaussian
    axis_bandwidth: float = 3.0
    use_hmh: bool = True
    num_rays: int = 50
    num_slices: int = 100
    roi_start: float = 0.2
    roi_end: float = 0.8
    max_bone_radius: float = 60.0   # pixels (legacy meaning)
    max_bone_radius_mm: float = 40.0  # robust mode: radius in mm (overrides pixels)
    despike_mm: float = 0.0           # robust mode: >0 removes isolated contour spikes larger than this (off by default)
    hole_min_mm: float = 10.0         # robust mode: openings through the cortex at least this wide and long are interpolated

    def radius_px(self, vox) -> float:
        if self.mode == "robust" and self.max_bone_radius_mm > 0:
            return max(8.0, self.max_bone_radius_mm / min(vox))
        return self.max_bone_radius

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
# Volume access: only the sub-volume needed is read and filtered
# --------------------------------------------------------------------------
def load_subvolume(s: Setup, base: Path, lo: np.ndarray, hi: np.ndarray, median_radius: int):
    """Return (array[z,y,x] float32 in HU, origin xyz) for the box lo..hi (inclusive, voxels)."""
    mm = np.memmap(base / s.raw, dtype=FORMATS[s.fmt], mode="r",
                   shape=(s.slices, s.height, s.width))
    r = median_radius
    lo = np.maximum(np.floor(lo).astype(int) - 2 - r, 0)
    hi = np.minimum(np.ceil(hi).astype(int) + 2 + r, [s.width - 1, s.height - 1, s.slices - 1])
    sub = np.asarray(mm[lo[2]:hi[2] + 1, lo[1]:hi[1] + 1, lo[0]:hi[0] + 1], dtype=np.float32)
    sub += np.float32(s.offset)
    if r > 0:
        sub = ndi.median_filter(sub, size=2 * r + 1, mode="nearest")
    return sub, lo


class Volume:
    def __init__(self, arr, origin):
        self.a = arr
        self.o = np.asarray(origin, dtype=float)

    def sample(self, pts):  # pts (..., 3) xyz in global voxel coords, trilinear, clamped
        p = pts - self.o
        coords = np.stack([p[..., 2], p[..., 1], p[..., 0]])
        return ndi.map_coordinates(self.a, coords, order=1, mode="nearest")


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------
def plane_vectors(lm0, lm1, lmd, vox, mode):
    vd = np.asarray(vox, float)
    u = (lm1 - lm0) * vd
    v = (lmd - lm0) * vd
    w = v - u * (np.dot(v, u) / np.dot(u, u))
    if mode == "legacy":
        lmp = lmd - w            # original mixes voxel and mm spaces here
        normal = (lmd - lmp) / vd
        binormal = np.cross(u, normal) / vd
        # unit steps in *voxel* space: sections are distorted when voxels are anisotropic
        return normal / np.linalg.norm(normal), binormal / np.linalg.norm(binormal)
    # robust: orthonormal frame in mm, one section pixel = min voxel size (square pixels in mm)
    step = float(vd.min())
    n_mm = w / np.linalg.norm(w)
    b_mm = np.cross(u, n_mm)
    b_mm /= np.linalg.norm(b_mm)
    return n_mm * step / vd, b_mm * step / vd


def reslice(vol: Volume, centers, normal, binormal, R):
    k = np.arange(2 * R + 1) - R
    X, Y = np.meshgrid(k, k)  # img[y, x]
    pts = (centers[:, None, None, :] + X[None, :, :, None] * normal + Y[None, :, :, None] * binormal)
    return vol.sample(pts).astype(np.float32)  # (n, 2R+1, 2R+1)


def sample_img(img, xs, ys):
    return ndi.map_coordinates(img, np.stack([np.asarray(ys, float), np.asarray(xs, float)]),
                               order=1, mode="nearest")


def gaussian_smooth(pts, beta):
    n = len(pts)
    d = np.arange(n)[:, None] - np.arange(n)[None, :]
    w = np.exp(-(d.astype(float) ** 2) / beta)
    return (w @ pts) / w.sum(1, keepdims=True)


def linear_smooth(pts):
    t = np.arange(len(pts))
    out = np.empty_like(pts)
    for c in range(3):
        b, a = np.polyfit(t, pts[:, c], 1)
        out[:, c] = a + b * t
    return out


# --------------------------------------------------------------------------
# Choice of the bone in a cross-section
# --------------------------------------------------------------------------
def pick_component(img, thresh, mode):
    """Return (centroid_offset_xy relative to (R,R), mask_of_chosen_bone or None)."""
    R = img.shape[0] // 2
    if mode == "robust":
        # separate dense cortex from supports/trays/soft tissue touching it
        hi = max(thresh, 0.3 * float(np.percentile(img, 99)))
        lo = max(150.0, 0.5 * hi)
        # hysteresis: objects above `lo` that contain clearly dense bone (> hi); keeps thin,
        # faint cortices (metaphyses) in one piece; small breaks closed (~2 px)
        disk = ndi.generate_binary_structure(2, 1)
        lab, n = ndi.label(ndi.binary_closing(img > lo, structure=disk, iterations=2, border_value=0))
        if n:
            dense = ndi.sum(img > hi, lab, index=np.arange(1, n + 1))
            keep = np.concatenate([[False], dense >= 3])
            lab, n = ndi.label(keep[lab])
    else:
        lab, n = ndi.label(img > thresh)  # 4-connectivity like the original
    if n == 0:
        if mode == "legacy":
            return np.array([-R, -R], float), None  # original quirk
        return np.zeros(2), None
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    if mode == "legacy":
        idx = int(np.argmax(sizes)) + 1  # largest object in the window
    else:
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
        cands = [i for i in range(1, n + 1) if sizes[i - 1] >= 6]
        # 1) the bone that surrounds the axis (even if it reaches the window edge, e.g. metaphysis)
        # 2) otherwise the closest object not crossing the window edge (edge = tray, neighbours)
        # 3) otherwise the closest object
        best, bestd = None, (np.inf, np.inf)
        for i in cands:
            m = lab == i
            if ndi.binary_fill_holes(m)[R, R]:
                d = (0, (i in border), -sizes[i - 1])
            else:
                yy, xx = np.nonzero(m)
                d = (1 + (i in border), np.min((xx - R) ** 2 + (yy - R) ** 2))
            if d < bestd:
                best, bestd = i, d
        if best is None:
            return np.zeros(2), None
        idx = best
    m = lab == idx
    yy, xx = np.nonzero(m)
    return np.array([xx.mean() - R, yy.mean() - R]), m


def clean_offsets(offs, valid, max_jump):
    """Robust mode: drop slices whose centre departs from the local linear trend
    of its neighbours (follows the shaft curvature, also at the ends), then fill
    the gaps by local linear inter/extrapolation."""
    n = len(offs)
    ok = valid.copy()

    def predict(i, idx):
        near = idx[idx != i]
        near = near[np.argsort(np.abs(near - i))[:10]]
        if len(near) < 3:
            return offs[near].mean(0) if len(near) else offs[i]
        return np.array([np.polyval(np.polyfit(near, offs[near, c], 1), i) for c in range(2)])

    for _ in range(3):
        idx = np.nonzero(ok)[0]
        if len(idx) < 4:
            break
        res = np.array([np.linalg.norm(offs[i] - predict(i, idx)) for i in range(n)])
        new_ok = valid & (res <= max_jump)
        if (new_ok == ok).all():
            break
        ok = new_ok
    if ok.sum() == 0:
        return np.zeros_like(offs), ok
    idx = np.nonzero(ok)[0]
    out = offs.copy()
    for i in np.nonzero(~ok)[0]:
        out[i] = predict(i, idx)
    return out, ok


def isolate(img, mask, dilate=2):
    """Keep only the chosen bone: everything farther than `dilate` px is set
    to the surrounding background level."""
    keep = ndi.binary_dilation(ndi.binary_fill_holes(mask), iterations=dilate)
    bg = img[~keep]
    fill = np.median(bg) if bg.size else img.min()
    out = img.copy()
    out[~keep] = fill
    return out


# --------------------------------------------------------------------------
# Ray casting (faithful to BoundarySegmentation.cs)
# --------------------------------------------------------------------------
class Rays:
    def __init__(self, img, maxr, k=1.0):
        self.img = img
        self.maxr = maxr
        # k = native voxel / section pixel: keeps the original windows (in voxels) at the same size in mm
        self.nchk = max(1, int(round(8 * k)))
        self.hmh_r = max(1, int(round(4 * k)))
        h, w = img.shape
        self.c = np.array([w / 2.0, h / 2.0])  # (float)Width/2 like the original

    def s(self, d, t):
        p = self.c[:, None] + d[:, None] * np.atleast_1d(t)[None, :]
        return sample_img(self.img, p[0], p[1])

    def fall(self, d, t0, th):
        ts = np.arange(t0, self.maxr + (self.nchk + 1) * DELTA, DELTA)
        f = self.s(d, ts)
        nmax = int(np.sum(ts < self.maxr))
        for k in range(1, nmax):
            if f[k - 1] >= th and f[k] < th:
                nxt = f[k + 1:k + 1 + self.nchk]
                if not np.any(nxt > th):
                    r = (th - f[k]) / (f[k - 1] - f[k]) * DELTA
                    return ts[k] - r
        return self.maxr

    def fall_rev(self, d, t0, th):
        ts = t0 - DELTA * np.arange(0, int(math.ceil(t0 / DELTA)) + 1)
        ts = ts[(ts > 0) | (np.arange(len(ts)) == 0)]
        f = self.s(d, ts)
        for k in range(1, len(ts)):
            if f[k - 1] >= th and f[k] < th:
                r = (th - f[k]) / (f[k - 1] - f[k]) * DELTA
                return ts[k] - r
        return 0.0

    def hmh(self, d, t0, th0, rc, rin=None, rout=None, local=False):
        rin = self.hmh_r if rin is None else rin
        rout = self.hmh_r if rout is None else rout
        r0 = rc(d, t0, th0)
        if rin == 0 and rout == 0:
            return r0
        v = self.s(d, r0 + np.arange(-rin, rout + 1, dtype=float))
        half = 0.5 * (min(th0, v.min()) + max(th0, v.max()))
        if local:
            # robust mode: look for the half-maximum crossing next to the edge found with
            # the prior threshold, not from the other side of the cortex (a less dense band
            # inside the cortex would otherwise be taken for the edge)
            if rc == self.fall_rev:
                t0 = min(t0, r0 + max(rout, 1))
            else:
                t0 = max(t0, r0 - max(rin, 1) - DELTA)
        return rc(d, t0, half)


def impute_cyclic(x, idx, radius, default, mode):
    n = len(x)
    vals = []
    for i in range(-radius, radius + 1):
        ii = (i + radius) if mode == "legacy" else (idx + i)  # original bug: ignores idx
        ii %= n
        if not np.isnan(x[ii]):
            vals.append(x[ii])
    return float(np.mean(vals)) if vals else default


def crack_inner(rs, d, rin, th, px_mm, min_bone_mm=1.0, max_gap_mm=1.5):
    """Inner boundary behind a crack. Walking inwards from the outer surface, the
    inner boundary stops at the first gap; a crack in the cortex is such a gap.
    If, from the centre, bone starts well before `rin`, is at least `min_bone_mm`
    thick before its first gap, and the gaps up to `rin` add up to at most
    `max_gap_mm`, the gap is a crack: the inner boundary is moved to where bone starts."""
    ts = np.arange(0.0, rin, DELTA)
    if len(ts) < 2:
        return rin
    above = rs.s(d, ts) >= th
    if not above.any():
        return rin
    i0 = int(np.argmax(above))
    if (rin - ts[i0]) * px_mm < min_bone_mm:
        return rin
    seg = above[i0:]
    first_gap = int(np.argmin(seg)) if not seg.all() else len(seg)
    gaps = (~seg).sum() * DELTA * px_mm
    if first_gap * DELTA * px_mm >= min_bone_mm and 0 < gaps <= max_gap_mm:
        return float(ts[i0])
    return rin


def inner_steps(rs, dirs, rin, rin0, th, px_mm, jump_mm=1.0):
    """Inner edge on a two-step profile. The half-maximum is taken between the section
    threshold and the cortical peak, so where a less dense layer lines the cavity the
    edge can be placed on the step to the dense layer, on a few rays only, and jump
    outwards. When a ray's inner edge lies more than `jump_mm` outside its neighbours
    (two on each side), and bone stays above the threshold from where it starts
    (`rin0`) up to that edge (no gap: not a canal or a crack), the edge is put where
    bone starts. Gaps, canals and real steps shared by the neighbours are kept."""
    m = len(rin)
    out = rin.copy()
    lim = jump_mm / px_mm
    for j in range(m):
        if np.isnan(rin[j]) or np.isnan(rin0[j]) or rin0[j] <= 0:
            continue
        nb = np.array([rin[(j + k) % m] for k in (-2, -1, 1, 2)])
        nb = np.nanmedian(nb) if np.isfinite(nb).any() else np.nan
        if np.isnan(nb) or rin[j] - nb <= lim or rin0[j] >= rin[j]:
            continue
        ts = np.arange(rin0[j] + 2 * DELTA, rin[j], DELTA)
        # a less dense layer is still bone (above half the threshold); a canal or a crack is not
        if len(ts) and (rs.s(dirs[j], ts) >= 0.5 * th).all() and abs(rin0[j] - nb) < rin[j] - nb:
            out[j] = rin0[j]
    return out


def boundaries(slices, p: Params, maxr, k=1.0, thresholds=None, px_mm=None):
    n = slices.shape[0]
    m = p.num_rays
    theta = 2 * np.pi / m * np.arange(m)
    dirs = np.stack([np.cos(theta), np.sin(theta)], 1)
    inner = np.zeros((n, m, 2))
    outer = np.zeros((n, m, 2))
    interp = np.zeros((n, m), bool)
    suspect = np.zeros((n, m), bool)
    alt = np.full((n, m, 2), np.nan)   # robust: (inner, outer) radius on low-density rays
    for i in range(n):
        rs = Rays(slices[i], maxr, k)
        th = p.prior_threshold if thresholds is None else float(thresholds[i])
        rin = np.full(m, np.nan)
        rout = np.full(m, np.nan)
        rin0 = np.full(m, np.nan)     # robust: inner edge at the section threshold
        for j in range(m):
            d = dirs[j]
            if p.use_hmh:
                loc = p.mode == "robust"
                t1 = rs.hmh(d, 0.0, th, rs.fall, local=loc)
                t2 = rs.hmh(d, t1 - 0.25, th, rs.fall_rev, 0, rs.hmh_r, local=loc)
                if loc:
                    rin0[j] = rs.fall_rev(d, t1 - 0.25, th)
                if loc and px_mm and t1 >= maxr - 0.01:
                    # no wall at the section threshold. If the ray still crosses bone (peak at
                    # least half the section threshold, far above air: a thin, poorly
                    # mineralised spot), measure it at half of its own peak. Used only if the
                    # opening turns out to be small (fill_openings), never inside a hole.
                    peak = float(rs.s(d, np.arange(0.0, maxr, DELTA)).max())
                    if peak >= 0.5 * th:
                        a1 = rs.hmh(d, 0.0, 0.5 * peak, rs.fall, local=True)
                        a2 = rs.hmh(d, a1 - 0.25, 0.5 * peak, rs.fall_rev, 0, rs.hmh_r, local=True)
                        if a1 < maxr - 0.01 and 0 < a2 < a1:
                            alt[i, j] = (a2, a1)
            else:
                t1 = rs.fall(d, 0.0, th)  # (rise from 0 then fall)
                t2 = rs.fall_rev(d, t1 - 1.0, th)
            if px_mm and p.mode == "robust" and not np.isnan(t2) and t2 > 0:
                t2 = crack_inner(rs, d, t2, th, px_mm)
            rin[j], rout[j] = t2, t1
        if px_mm and p.mode == "robust" and p.use_hmh:
            rin = inner_steps(rs, dirs, rin, rin0, th, px_mm)
        rin_i = np.array([rin[j] if not np.isnan(rin[j]) else
                          impute_cyclic(rin, j, 5, rout[j], p.mode) for j in range(m)])
        rout_i = np.array([impute_cyclic(rout, j, 5, rin_i[j], p.mode) if rout[j] < rin_i[j]
                           else rout[j] for j in range(m)])
        if p.mode == "robust":
            # rays with no wall = opening through the cortex (sampling hole, break).
            # Nothing is invented here: the outer surface is carried across the opening
            # and the thickness there is 0. Large holes are interpolated later
            # (fill_openings), once their size over several sections is known.
            op = (rout >= maxr - 0.01) | np.isnan(rout)
            sus = outlier_rays(np.where(op, np.nan, rout_i)) | outlier_rays(np.where(op, np.nan, rin_i))
            sus |= ((rin_i <= 0.01) | np.isnan(rin_i)) & ~op
            if op.any() and not op.all():
                est = cyclic_fill(np.nan_to_num(rout_i), op)
                rout_i = np.where(op, est, rout_i)
                rin_i = np.where(op, est, rin_i)
            interp[i] = op               # opened[i]
            suspect[i] = sus
        inner[i] = rin_i[:, None] * dirs
        outer[i] = rout_i[:, None] * dirs
    return inner, outer, interp, suspect, alt


def _label_cyclic(mask):
    """Connected components of a (slices x rays) mask, rays being cyclic."""
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n and mask.shape[1] > 1:
        parent = list(range(n + 1))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for i in range(mask.shape[0]):
            for di in (-1, 0, 1):
                ii = i + di
                if 0 <= ii < mask.shape[0]:
                    a, b = lab[i, -1], lab[ii, 0]
                    if a and b:
                        parent[find(a)] = find(b)
        lab = np.vectorize(lambda v: find(v) if v else 0)(lab)
    return lab


def fill_openings(inner, outer, opened, px_mm, spacing_mm, min_diam_mm=10.0):
    """Openings through the cortex. Each opening (connected over rays and sections)
    at least `min_diam_mm` wide around the section AND long along the axis is a hole
    (e.g. aDNA sampling): its thickness is interpolated around the section from the
    intact rays. Smaller openings (cracks, small defects) keep thickness 0.
    Returns inner, outer, codes (1 = interpolated hole, 2 = small opening) and the
    list of hole diameters in mm."""
    n, m, _ = inner.shape
    codes = np.zeros((n, m), np.int8)
    if not opened.any():
        return inner, outer, codes, []
    theta = 2 * np.pi / m * np.arange(m)
    dirs = np.stack([np.cos(theta), np.sin(theta)], 1)
    rin = np.einsum("nmk,mk->nm", inner, dirs)
    rout = np.einsum("nmk,mk->nm", outer, dirs)
    # rays at the edge of an opening where the outer wall was found but no inner wall
    # (inner radius 0): they belong to the opening, and must not be used to interpolate it
    zero = (rin <= 0.01) & ~opened
    opened = opened.copy()
    while True:
        add = zero & ~opened & (np.roll(opened, 1, 1) | np.roll(opened, -1, 1))
        if not add.any():
            break
        opened |= add
    lab = _label_cyclic(opened)
    arc = rout * px_mm * (2 * np.pi / m)                    # mm of circumference per ray
    holes = []
    for k in np.unique(lab[lab > 0]):
        comp = lab == k
        rows = np.nonzero(comp.any(1))[0]
        width = max(arc[i][comp[i]].sum() for i in rows)     # around the section
        length = len(rows) * spacing_mm                     # along the axis
        d = min(width, length)                              # a crack is long but narrow
        if d >= min_diam_mm:
            holes.append(d)
            codes[comp] = 1
            for i in np.nonzero(comp.any(1))[0]:
                b = comp[i]
                good = ~opened[i] & ~zero[i]
                if good.any():
                    rin[i] = np.where(b, np.minimum(cyclic_fill(np.where(good, rin[i], 0), ~good), rout[i]), rin[i])
        else:
            codes[comp] = 2
            rin[comp] = rout[comp]          # thickness 0 across the opening
    return rin[..., None] * dirs, rout[..., None] * dirs, codes, holes


def failed_sections(inner, outer, px_mm, thr_mm=1.0, frac=0.2):
    """Sections where more than `frac` of the rays jump by more than thr_mm with
    respect to the neighbouring sections (contour lost in a neighbouring object or
    in the cavity). Reported only, never modified."""
    n, m, _ = inner.shape
    if n < 5:
        return np.array([], int)
    theta = 2 * np.pi / m * np.arange(m)
    dirs = np.stack([np.cos(theta), np.sin(theta)], 1)
    jump = np.zeros((n, m), bool)
    for b in (inner, outer):
        r = np.einsum("nmk,mk->nm", b, dirs)
        jump |= np.abs(r - _med(r, 5, 0)) > thr_mm / px_mm
    return np.nonzero(jump.mean(1) > frac)[0]


def _med(r, size, axis):
    """Median of the neighbours along one axis (slices: edge padding; rays: cyclic)."""
    h = size // 2
    if axis == 0:
        pad = np.pad(r, ((h, h), (0, 0)), mode="edge")
        st = np.stack([pad[k:k + len(r)] for k in range(size) if k != h])
    else:
        st = np.stack([np.roll(r, s, axis=1) for s in range(-h, h + 1) if s != 0])
    return np.median(st, axis=0)


def despike(inner, outer, interp, px_mm, thr_mm=1.0, section_frac=0.2):
    """Remove isolated spikes from the contours (slice x ray maps of radii).
    A radius is a spike when it differs by more than thr_mm both from its neighbours
    along the axis (2 slices on each side) and around the section (2 rays on each
    side): continuous anatomical features (linea aspera, crests) are kept.
    Sections where more than `section_frac` of the rays jump along the axis are
    rebuilt from the neighbouring sections. Returns (inner, outer, interp, n_points,
    rebuilt_sections)."""
    n, m, _ = inner.shape
    theta = 2 * np.pi / m * np.arange(m)
    dirs = np.stack([np.cos(theta), np.sin(theta)], 1)
    thr = thr_mm / px_mm
    rin = np.einsum("nmk,mk->nm", inner, dirs)
    rout = np.einsum("nmk,mk->nm", outer, dirs)
    jump = np.zeros((n, m), bool)
    spikes = []
    for r, outer_surface in ((rin, False), (rout, True)):
        ea, ec = r - _med(r, 5, 0), r - _med(r, 5, 1)
        da, dc = np.abs(ea) > thr, np.abs(ec) > thr
        jump |= da
        sp = da & dc
        if outer_surface:
            # never cut a bump of the outer surface (linea aspera, crests): only notches
            sp &= (ea < 0) & (ec < 0)
        spikes.append(sp)
    whole = np.nonzero(jump.mean(1) > section_frac)[0] if n >= 5 else np.array([], int)
    good_rows = np.setdiff1d(np.arange(n), whole)
    if len(whole) and len(good_rows) >= 2:
        for r in (rin, rout):
            for j in range(m):
                r[whole, j] = np.interp(whole, good_rows, r[good_rows, j])
    else:
        whole = np.array([], int)
    for r, sp in zip((rin, rout), spikes):
        sp[whole] = False
        if sp.any():
            v = np.where(sp, np.nan, r)
            pad = np.pad(v, ((2, 2), (0, 0)), mode="edge")
            import warnings as _w
            with np.errstate(all="ignore"), _w.catch_warnings():
                _w.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(np.stack([pad[k:k + n] for k in range(5)]), axis=0)
            med = np.where(np.isnan(med), _med(np.nan_to_num(v, nan=np.nanmedian(r)), 5, 1), med)
            r[sp] = med[sp]
    # narrow features that persist over several slices (nutrient canal, crack,
    # intracortical porosity): inner contour shooting into the cortex, or notch in the
    # outer contour, at most 2 rays wide. The cortex is bridged around the section.
    narrow_thr = 1.5 * thr
    for r, sp, sign in ((rin, spikes[0], 1.0), (rout, spikes[1], -1.0)):
        for _ in range(2):
            nb = _med(r, 5, 1)
            bad = sign * (r - nb) > narrow_thr
            if not bad.any():
                break
            r[bad] = nb[bad]
            sp |= bad
    spike = spikes[0] | spikes[1]
    rin = np.minimum(rin, rout)
    changed = spike.copy()
    changed[whole] = True
    interp = interp | changed
    return (rin[..., None] * dirs, rout[..., None] * dirs, interp,
            int(spike.sum()), whole)


def outlier_rays(r, k=3, tol=0.35):
    """Rays whose radius departs from the median of their 2k cyclic neighbours by
    more than tol (relative). NaN = unknown, ignored in the medians."""
    nb = np.stack([np.roll(r, s) for s in range(-k, k + 1) if s != 0])
    import warnings as _w
    with np.errstate(all="ignore"), _w.catch_warnings():
        _w.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(nb, axis=0)
        bad = np.abs(r - med) > tol * np.maximum(med, 1.0)
    return np.nan_to_num(bad, nan=False).astype(bool) & ~np.isnan(r)


def cyclic_fill(r, bad):
    t = np.arange(len(r))
    good = ~bad
    return np.interp(t, t[good], r[good], period=len(r))


def repair_rays(r, k=3, tol=0.35):
    """Replace rays whose radius departs from the median of their 2k cyclic
    neighbours by more than tol (relative), by interpolation."""
    m = len(r)
    nb = np.stack([np.roll(r, s) for s in range(-k, k + 1) if s != 0])
    med = np.median(nb, axis=0)
    bad = np.abs(r - med) > tol * np.maximum(med, 1.0)
    if bad.all() or not bad.any():
        return r
    t = np.arange(m)
    good = ~bad
    return np.interp(t, t[good], r[good], period=m)


def bad_sections(inner, outer, ca, maxr):
    """Indices of sections whose contours look wrong: outer contour not found
    (rays reaching the search radius), inner contour collapsed, or total area
    far from that of neighbouring sections."""
    ro = np.linalg.norm(outer, axis=2)
    ri = np.linalg.norm(inner, axis=2)
    n = len(ca)
    ta = ca[:, 1]
    med = np.array([np.median(ta[max(0, i - 4):i + 5]) for i in range(n)])
    bad = ((ro >= maxr - 0.01).mean(1) > 0.1) | ((ri <= 0.01).mean(1) > 0.2) | \
          (np.abs(ta - med) > 0.3 * np.maximum(med, 1e-6))
    return np.nonzero(bad)[0]


def thickness(inner, outer, normal, binormal, vox):
    vd = np.asarray(vox, float)
    n, m, _ = inner.shape
    out = np.zeros((n, m))
    for i in range(n):
        a0 = inner[i]
        a1 = np.roll(inner[i], -1, axis=0)
        seg = a1 - a0
        l2 = (seg ** 2).sum(1)
        for j in range(m):
            b = outer[i, j]
            t = np.where(l2 > 1e-12, ((b - a0) * seg).sum(1) / np.where(l2 > 1e-12, l2, 1), 0)
            t = np.clip(t, 0, 1)
            proj = a0 + t[:, None] * seg
            k = np.argmin(((proj - b) ** 2).sum(1))
            diff = (b - proj[k])
            world = diff[0] * normal + diff[1] * binormal
            out[i, j] = np.linalg.norm(world * vd)
    return out


def areas(bnd, normal, binormal, vox):
    vd = np.asarray(vox, float)
    w = (bnd[..., 0:1] * normal + bnd[..., 1:2] * binormal) * vd  # (n, m, 3) mm
    w1 = np.roll(w, -1, axis=1)
    return 0.5 * np.linalg.norm(np.cross(w, w1), axis=2).sum(1)


# --------------------------------------------------------------------------
# Main entry
# --------------------------------------------------------------------------
@dataclass
class Result:
    setup: Setup
    params: Params
    axis: np.ndarray           # (n,3) voxel coords
    normal: np.ndarray
    binormal: np.ndarray
    slices: np.ndarray         # reslices used for segmentation (n, 2R+1, 2R+1)
    inner: np.ndarray          # (n, m, 2) px in plane
    outer: np.ndarray
    thickness: np.ndarray      # (n, m) mm
    ca: np.ndarray             # (n, 2) mm²: inner (medullary), outer (total)
    warnings: list = field(default_factory=list)
    info: list = field(default_factory=list)
    interpolated: np.ndarray = None   # (n, m) True where thickness was interpolated
    flags: np.ndarray = None          # (n, m) 0 measured, 1 interpolated hole, 2 small opening (thickness 0), 3 unreliable


def extract(s: Setup, base: Path, p: Params, progress=lambda f, msg: None) -> Result:
    base = Path(base)
    maxr = float(p.radius_px(s.vox))
    R = int(maxr + 1)  # reslice half-size, as in the original ((int)(MaxBoneRadius + 1))
    normal, binormal = plane_vectors(s.lm0, s.lm1, s.lmd, s.vox, p.mode)
    ts = np.linspace(p.roi_start, p.roi_end, p.num_slices)
    origins = s.lm0[None, :] + (s.lm1 - s.lm0)[None, :] * ts[:, None]

    # bounding box of everything that will be sampled (axis may move by <= R)
    reach = 2 * (R + 2) * (np.abs(normal) + np.abs(binormal))
    lo = origins.min(0) - reach
    hi = origins.max(0) + reach
    progress(0.05, "Reading and filtering the sub-volume")
    arr, org = load_subvolume(s, base, lo, hi, p.median_radius)
    vol = Volume(arr, org)

    progress(0.3, "Reslicing along the axis")
    sl = reslice(vol, origins, normal, binormal, R)
    warnings = []
    info = []  # informative notes (do not make the bone "to check")

    if p.axis_detection != "landmarks":
        passes = 1 if p.mode == "legacy" else 2
        for it in range(passes):
            res = [pick_component(sl[i], p.axis_threshold, p.mode) for i in range(len(sl))]
            offs = np.array([o for o, _ in res])
            valid = np.array([m is not None for _, m in res])
            if p.mode == "robust":
                offs, ok = clean_offsets(offs, valid, max_jump=max(3.0, 0.15 * maxr))
                bad = int((~ok).sum())
                if it == passes - 1 and bad:
                    warnings.append(f"{bad} section(s): unreliable bone centre, interpolated")
            elif (~valid).any():
                warnings.append(f"{int((~valid).sum())} section(s) with no bone above {p.axis_threshold:g} HU")
            refined = origins + offs[:, 0:1] * normal + offs[:, 1:2] * binormal
            if p.axis_detection == "gaussian":
                refined = gaussian_smooth(refined, p.axis_bandwidth)
            elif p.axis_detection == "linear":
                refined = linear_smooth(refined)
            origins = refined
            progress(0.35 + 0.1 * it, "Reslicing along the refined axis")
            sl = reslice(vol, origins, normal, binormal, R)

    seg = sl
    if p.mode == "robust":
        seg = sl.copy()
        lost = 0
        thresholds = np.full(len(seg), p.prior_threshold, dtype=float)
        moved = 0
        for i in range(len(seg)):
            o, m = pick_component(seg[i], p.axis_threshold, "robust")
            if m is not None:
                # rays must start inside the medullary cavity: if the section centre is off
                # (e.g. on the cortex at the shaft ends), move this section onto the bone centroid
                filled = ndi.binary_fill_holes(m)
                if (not filled[R, R]) or np.linalg.norm(o) > 0.25 * maxr:
                    yy, xx = np.nonzero(filled)
                    d = np.array([xx.mean() - R, yy.mean() - R])
                    origins[i] = origins[i] + d[0] * normal + d[1] * binormal
                    seg[i] = reslice(vol, origins[i:i + 1], normal, binormal, R)[0]
                    sl[i] = seg[i]
                    o, m = pick_component(seg[i], p.axis_threshold, "robust")
                    moved += 1
            if m is not None:
                # low-density (poorly preserved) cortex: keep the prior threshold below half
                # of the cortical density, otherwise rays go through the cortex
                thresholds[i] = min(p.prior_threshold, 0.5 * float(np.median(seg[i][m])))
                seg[i] = isolate(seg[i], m)
            else:
                lost += 1
        if lost:
            warnings.append(f"{lost} section(s) with no bone after axis refinement")

    progress(0.55, "Detecting contours")
    k = (max(s.vox) / min(s.vox)) if p.mode == "robust" else 1.0
    inner, outer, opened, suspect, alt = boundaries(seg, p, maxr, k, thresholds if p.mode == "robust" else None,
                                               px_mm=min(s.vox) if p.mode == "robust" else None)
    flags = np.zeros(opened.shape, np.int8)
    pct = lambda rows: p.roi_start + (p.roi_end - p.roi_start) * np.asarray(rows) / max(len(opened) - 1, 1)
    if p.mode == "robust":
        px = min(s.vox)   # robust reslicing: isotropic pixels of the smallest voxel size
        spacing = float(np.linalg.norm(np.diff(origins * np.asarray(s.vox), axis=0), axis=1).mean())
        inner, outer, codes, holes = fill_openings(inner, outer, opened, px, spacing, p.hole_min_mm)
        # small openings where the ray still crosses (low-density) bone: measured, not 0
        lowd = (codes == 2) & np.isfinite(alt[..., 0])
        if lowd.any():
            th_ = 2 * np.pi / p.num_rays * np.arange(p.num_rays)
            dr = np.stack([np.cos(th_), np.sin(th_)], 1)
            ii, jj = np.nonzero(lowd)
            inner[ii, jj] = alt[ii, jj, 0, None] * dr[jj]
            outer[ii, jj] = alt[ii, jj, 1, None] * dr[jj]
            codes[lowd] = 0
            info.append(f"{int(lowd.sum())} ray(s) of low-density cortex measured at half the height of their own peak")
        flags = codes.copy()
        if holes:
            rows = np.nonzero((codes == 1).any(1))[0]
            info.append(f"{len(holes)} through-hole(s) of Ø ≥ {p.hole_min_mm:g} mm "
                        f"({', '.join(f'{d:.0f}' for d in holes)} mm) interpolated, {pct(rows).min():.0%}–{pct(rows).max():.0%}")
        if (codes == 2).any():
            rows = np.nonzero((codes == 2).any(1))[0]
            info.append(f"opening(s) of Ø < {p.hole_min_mm:g} mm: thickness 0 on {int((codes == 2).sum())} ray(s), "
                        f"{pct(rows).min():.0%}–{pct(rows).max():.0%}")
        failed = failed_sections(inner, outer, px)
        flags[(flags == 0) & suspect] = 3
        flags[failed] = np.where(flags[failed] == 0, 3, flags[failed])
        if len(failed):
            warnings.append(f"{len(failed)} unreliable section(s) (contour lost) at "
                            + ", ".join(f"{x:.0%}" for x in pct(failed)[:12]) + ("…" if len(failed) > 12 else ""))
        if (flags == 3).any():
            info.append(f"{(flags == 3).mean():.1%} of values flagged unreliable (code 3 in *_flags.csv)")
    interp = flags == 1
    if p.mode == "robust" and p.despike_mm > 0:
        px = min(s.vox)   # robust reslicing: isotropic pixels of the smallest voxel size
        inner, outer, interp, nsp, whole = despike(inner, outer, interp, px, p.despike_mm)
        if nsp or len(whole):
            msg = f"{nsp} isolated spike(s) removed from the contours"
            if len(whole):
                pos = p.roi_start + (p.roi_end - p.roi_start) * whole / max(len(interp) - 1, 1)
                msg += "; section(s) rebuilt from neighbours at " + ", ".join(f"{x:.0%}" for x in pos[:12])
                msg += "…" if len(pos) > 12 else ""
            if len(whole) > 2:   # one or two failed sections are repaired; more = extraction to check
                warnings.append(f"{len(whole)} failed section(s), rebuilt from neighbours")
            info.append(msg)
        flags[interp & (flags == 0)] = 1
    if p.mode == "robust" and np.any(thresholds < p.prior_threshold):
        warnings_low = int(np.sum(thresholds < p.prior_threshold))
        info.append(f"low-density cortex: threshold lowered on {warnings_low} section(s) "
                    f"(down to {thresholds.min():.0f} HU)")
    progress(0.9, "Thickness and areas")
    th = thickness(inner, outer, normal, binormal, s.vox)
    ca = np.stack([areas(inner, normal, binormal, s.vox), areas(outer, normal, binormal, s.vox)], 1)

    bad = bad_sections(inner, outer, ca, maxr)
    if len(bad):
        pos = p.roi_start + (p.roi_end - p.roi_start) * bad / max(len(ca) - 1, 1)
        warnings.append(f"{len(bad)} doubtful section(s) at " + ", ".join(f"{x:.0%}" for x in pos[:12])
                        + ("…" if len(bad) > 12 else ""))
    progress(1.0, "Done")
    return Result(s, p, origins, normal, binormal, seg, inner, outer, th, ca, warnings, info, flags == 1, flags)


# --------------------------------------------------------------------------
# Output (same files and layout as the original program)
# --------------------------------------------------------------------------
def _f(x):
    return f"{x:.7g}"


def axis_csv(r: Result):
    a = r.axis
    c = (a - a[len(a) // 2]) * np.asarray(r.setup.vox)
    return "".join(",".join(_f(v) for v in row) + "\n" for row in c)


def mesh_obj(r: Result, bnd):
    a = r.axis
    n, m, _ = bnd.shape
    pts = (a[:, None, :] + bnd[..., 0:1] * r.normal + bnd[..., 1:2] * r.binormal - a[n // 2])
    pts = pts * np.asarray(r.setup.vox)
    lines = [f"v {_f(x)} {_f(y)} {_f(z)}" for x, y, z in pts.reshape(-1, 3)]
    for i in range(n - 1):
        for j in range(m):
            j1 = (j + 1) % m
            lines.append(f"f {1 + i * m + j} {1 + i * m + j1} {1 + (i + 1) * m + j}")
            lines.append(f"f {1 + i * m + j1} {1 + (i + 1) * m + j1} {1 + (i + 1) * m + j}")
    return "\n".join(lines) + "\n"


def matrix_csv(m):
    return "".join(",".join(_f(v) for v in row) + "\n" for row in m)


def save(r: Result, outdir: Path):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    s = r.setup
    written = []
    if s.out_thickness:
        (outdir / s.out_thickness).write_text(matrix_csv(r.thickness))
        written.append(s.out_thickness)
    if s.out_axis:
        (outdir / s.out_axis).write_text(axis_csv(r))
        (outdir / (s.out_axis + ".inner.obj")).write_text(mesh_obj(r, r.inner))
        (outdir / (s.out_axis + ".outer.obj")).write_text(mesh_obj(r, r.outer))
        written += [s.out_axis, s.out_axis + ".inner.obj", s.out_axis + ".outer.obj"]
    if s.out_ca:
        (outdir / s.out_ca).write_text(matrix_csv(r.ca))
        written.append(s.out_ca)
    if r.interpolated is not None and s.out_thickness:
        # same layout as *_thickness.csv: 1 = interpolated value, 0 = measured
        f = re.sub(r"_thickness\.csv$", "", s.out_thickness, flags=re.I) + "_interpolated.csv"
        (outdir / f).write_text(matrix_csv(r.interpolated.astype(int)))
        if r.flags is not None:
            # 0 = measured, 1 = interpolated (hole >= hole_min_mm), 2 = small opening (thickness 0),
            # 3 = unreliable (lost contour, outlying ray): to exclude or check
            g = re.sub(r"_thickness\.csv$", "", s.out_thickness, flags=re.I) + "_flags.csv"
            (outdir / g).write_text(matrix_csv(r.flags.astype(int)))
        written.append(f)
    return written
