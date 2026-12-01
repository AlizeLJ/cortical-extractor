"""Build a batch directly from Fiji landmark files (.points, "namedpointset" XML)
plus one small table of scan parameters (one line per .raw, filled once).

File naming expected:  <scan>_<bone name>.points, where <scan> is the .raw file
name without extension, e.g.  scan1_F01_d.points  -> scan1.raw, bone F01_d
                              scan1_sagital_F02_g.points -> scan1_sagital.raw
Point order in the file: 0 = proximal, 1 = distal, 2 = orientation.
Coordinates may be in voxels (uncalibrated image) or in mm (calibrated image);
mm are converted to voxels with the scan's voxel size.
"""
from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import core

SCAN_COLS = ["raw", "width", "height", "slices", "format", "voxel_x", "voxel_y", "voxel_z", "offset"]


# --------------------------------------------------------------------------
# Landmarks
# --------------------------------------------------------------------------
@dataclass
class Landmarks:
    file: Path
    scan: str          # raw stem, e.g. scan1_sagital
    name: str          # bone name, e.g. F01_d
    points: list       # list of (x, y, z) or None when not placed
    problems: list = field(default_factory=list)

    @property
    def complete(self):
        return len(self.points) >= 3 and all(p is not None for p in self.points[:3])

    @property
    def in_mm(self):
        vals = [v for p in self.points if p is not None for v in p]
        return bool(vals) and any(abs(v - round(v)) > 1e-6 for v in vals)


def read_points(path: Path) -> list:
    root = ET.parse(path).getroot()
    out = []
    for p in root.iter("pointworld"):
        if p.get("set") == "true" and p.get("x") is not None:
            out.append((float(p.get("x")), float(p.get("y")), float(p.get("z"))))
        else:
            out.append(None)
    return out


def split_name(stem: str, known_scans: list[str]):
    """'scan1_sagital_F01_d' -> ('scan1_sagital', 'F01_d'); longest known scan wins."""
    for sc in sorted(known_scans, key=len, reverse=True):
        if stem.startswith(sc + "_"):
            return sc, stem[len(sc) + 1:].strip("_")
    m = re.match(r"(tomo_\d+(?:_sagital)?)_(.+)$", stem)
    if m:
        return m.group(1), m.group(2).strip("_")
    return None, stem


def scan_landmarks(folder: Path, raw_dir: Path) -> list[Landmarks]:
    known = [p.stem for p in Path(raw_dir).glob("*.raw") if not p.name.startswith("._")]
    out = []
    for f in sorted(Path(folder).glob("*.points")):
        if f.name.startswith("._"):
            continue
        scan, name = split_name(f.stem, known)
        lm = Landmarks(f, scan or "", name, [])
        try:
            lm.points = read_points(f)
        except Exception as e:
            lm.problems.append(f"unreadable file: {e}")
            out.append(lm)
            continue
        if not scan:
            lm.problems.append("file name not recognised (expected: <scan>_<bone>.points)")
        if not lm.complete:
            n = sum(p is not None for p in lm.points)
            lm.problems.append(f"{n} of 3 points placed")
        out.append(lm)
    # same bone twice (e.g. scan1_F01_d and scan1_F01_d_points)
    seen = {}
    for lm in out:
        key = (lm.scan, re.sub(r"_points$", "", lm.name))
        if key in seen:
            lm.problems.append(f"doublon possible de {seen[key].file.name}")
        else:
            seen[key] = lm
    return out


# --------------------------------------------------------------------------
# Scan parameters
# --------------------------------------------------------------------------
def read_scans(path: Path) -> dict[str, dict]:
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return {Path(r["raw"]).stem: r for r in rows if r.get("raw")}


def write_scans(path: Path, scans: dict[str, dict]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SCAN_COLS)
        w.writeheader()
        for k in sorted(scans):
            w.writerow({c: scans[k].get(c, "") for c in SCAN_COLS})


def _f(x):
    try:
        return float(str(x).replace(",", "."))
    except (TypeError, ValueError):
        return None


def guess_scan(stem: str, raw_dir: Path, scans: dict[str, dict]) -> tuple[dict, list[str]]:
    """Fill a scan's parameters from the table, its axial/sagittal twin and the file itself."""
    notes = []
    r = dict(scans.get(stem, {}))
    r["raw"] = stem + ".raw"
    f = Path(raw_dir) / r["raw"]
    sag = stem.endswith("_sagital")
    twin = scans.get(stem[: -len("_sagital")] if sag else stem + "_sagital", {})
    if not r.get("format"):
        r["format"] = twin.get("format") or "u16b"
    item = np.dtype(core.FORMATS.get(r["format"], ">u2")).itemsize
    if f.exists() and not (r.get("width") and r.get("height") and r.get("slices")):
        n = f.stat().st_size // (item * 512 * 512)
        r["width"], r["height"], r["slices"] = (512, n, 512) if sag else (512, 512, n)
        notes.append("dimensions deduced from the file size")
    if not all(_f(r.get(c)) for c in ("voxel_x", "voxel_y", "voxel_z")):
        tv = [_f(twin.get(c)) for c in ("voxel_x", "voxel_y", "voxel_z")]
        if all(tv):
            # sagittal export = axial with axes permuted: sag(x, y, z) = axial(y, z, x)
            vx, vy, vz = (tv[1], tv[2], tv[0]) if sag else (tv[2], tv[0], tv[1])
            r["voxel_x"], r["voxel_y"], r["voxel_z"] = vx, vy, vz
            notes.append("voxel size deduced from the " + ("axial" if sag else "sagittal") + " scan")
        else:
            notes.append("VOXEL SIZE MISSING")
    if r.get("offset") in (None, ""):
        try:
            s = to_setup_dummy(r)
            off = core.suggest_offset(s, raw_dir)
            if off is not None:
                r["offset"] = off
                notes.append("offset detected automatically")
        except Exception:
            pass
    return r, notes


def to_setup_dummy(r: dict) -> core.Setup:
    w, h, n = int(_f(r["width"])), int(_f(r["height"])), int(_f(r["slices"]))
    c = np.array([w / 2, h / 2, n / 2])
    return core.Setup(r["raw"], w, h, n, r["format"],
                      tuple(_f(r.get(k)) or 1.0 for k in ("voxel_x", "voxel_y", "voxel_z")),
                      0.0, c, c, c, "", "", "")


# --------------------------------------------------------------------------
# Batch
# --------------------------------------------------------------------------
def build_batch(points_dir: Path, raw_dir: Path, scans_csv: Path, tables=()):
    """Return (setups, report_rows, scans, notes). Landmarks come from the .points
    files; `tables` (CSV) add bones that have no .points file. When a bone is in
    both, the .points file wins and differences are reported."""
    scans = read_scans(scans_csv)
    lms = scan_landmarks(points_dir, raw_dir) if points_dir and Path(points_dir).is_dir() else []
    have = {(lm.scan, lm.name.lower()): lm for lm in lms}
    for t in tables:
        for tl in landmarks_from_table(t):
            key = (tl.scan, tl.name.lower())
            if key in have:
                pl = have[key]
                if pl.complete:
                    d = np.abs(np.array(pl.points[:3], float) - np.array(tl.points, float)).max()
                    if d > 0.5:
                        pl.problems_info = getattr(pl, "problems_info", []) + [
                            f"differs from {Path(t).name} (max difference {d:g} voxels): .points file used"]
                continue
            if getattr(tl, "problems_table", None):
                tl.problems_info = [tl.problems_table]
            have[key] = tl
            lms.append(tl)
    filled, notes = {}, {}
    for st in sorted({lm.scan for lm in lms if lm.scan}):
        filled[st], notes[st] = guess_scan(st, raw_dir, {**scans, **filled})
    setups, report = [], []
    for lm in lms:
        probs = list(lm.problems)
        sc = filled.get(lm.scan)
        setup = None
        if sc is not None and lm.complete:
            vox = tuple(_f(sc.get(k)) for k in ("voxel_x", "voxel_y", "voxel_z"))
            if not all(vox):
                probs.append("voxel size of the scan unknown")
            else:
                pts = np.array(lm.points[:3], float)
                unit = "voxels"
                if lm.in_mm:
                    pts = pts / np.asarray(vox)
                    unit = "mm → voxels"
                    if np.abs(pts - np.round(pts)).max() > 0.05:
                        probs.append("mm coordinates are not multiples of the voxel size: check the calibration")
                setup = core.Setup(
                    sc["raw"], int(_f(sc["width"])), int(_f(sc["height"])), int(_f(sc["slices"])),
                    sc["format"], vox, _f(sc.get("offset")) or 0.0,
                    pts[0], pts[1], pts[2],
                    f"{lm.name}_thickness.csv", f"{lm.name}_axis.csv", f"{lm.name}_CA.csv")
                if not probs:
                    setups.append(setup)
                report.append({"file": lm.file.name, "scan": sc["raw"], "bone": lm.name, "units": unit,
                               "status": "ok" if not probs else "excluded",
                               "remarks": "; ".join(probs + getattr(lm, "problems_info", []))})
                continue
        report.append({"file": lm.file.name, "scan": (sc or {}).get("raw", lm.scan), "bone": lm.name,
                       "units": "", "status": "excluded", "remarks": "; ".join(probs) or "scan not found"})
    return setups, report, filled, notes


def write_batch(setups: list[core.Setup], path: Path):
    """Same format as the original batch CSV (keeps a trace of what was run)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        for s in setups:
            vals = [s.raw, s.width, s.height, s.slices, s.fmt, *s.vox, s.offset,
                    *[f"{v:g}" for v in (*s.lm0, *s.lm1, *s.lmd)],
                    s.out_thickness, s.out_axis, s.out_ca]
            f.write(",".join(str(v) for v in vals) + "\n")


# --------------------------------------------------------------------------
# Landmarks typed in a table (old batch CSV, or a spreadsheet exported as CSV
# with the bone name in the first column). Only the scan name and the 9
# landmark coordinates are used: everything else comes from the scan table,
# so copy errors in dimensions, voxels or output names do not matter.
# --------------------------------------------------------------------------
def _norm_scan(raw: str) -> str:
    r = raw.strip().replace(".raw", "").strip()
    return re.sub(r"[ ._]*sagital.*$", "_sagital", r)


def landmarks_from_table(path: Path) -> list[Landmarks]:
    path = Path(path)
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    out = []
    for line in text.splitlines():
        sep = ";" if line.count(";") > line.count(",") else ","
        r = [x.strip().strip('"') for x in line.split(sep)]
        if len(r) < 19:
            continue
        ri = 0 if re.search(r"tomo|\.raw", r[0], re.I) else 1   # column holding the scan
        try:
            v = [float(x.replace(",", ".")) for x in r[ri + 9: ri + 18]]
        except ValueError:
            continue
        lm = Landmarks(path, _norm_scan(r[ri]), "", [tuple(v[0:3]), tuple(v[3:6]), tuple(v[6:9])])
        if ri == 1:
            lm.name = r[0]
        else:
            outs = [re.sub(r"_(thickness|axis|CA)\.csv$", "", x, flags=re.I) for x in r[18:21] if x]
            lm.name = max(set(outs), key=outs.count) if outs else Path(r[0]).stem
            if len(set(outs)) > 1:
                lm.problems_table = f"inconsistent output names in the table: {', '.join(r[18:21])}"
        out.append(lm)
    return out
