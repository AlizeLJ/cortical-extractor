"""Diaphyseal curvature from the medial axis (port of radius_medial_axis.R).

Same method as the R script: fit a plane to the axis points, project them on
it, fit a circle by least squares (Bullock's method), report r and kappa = 1/r.
One correction: the plane is fitted by PCA (normal = direction of least
variance). The R version regressed the 3rd coordinate on the first two and
used the coefficients as the normal, which is only right for some
orientations of the bone in the scan (errors up to x2 on real bones).

Command line:  python -m corticalx.curvature <results folder>
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

COLS = ["name", "radius_mm", "kappa_per_mm", "kappa_per_m", "rmse_mm", "chord_mm", "sagitta_mm", "remark"]


def lsfit_circle(u):
    """Least-squares circle in 2D (same equations as lsfit.circle in R)."""
    x0 = u.mean(0)
    v = u - x0
    suu, svv, suv = (v[:, 0] ** 2).sum(), (v[:, 1] ** 2).sum(), (v[:, 0] * v[:, 1]).sum()
    rhs = 0.5 * np.array([(v[:, 0] ** 3).sum() + (v[:, 0] * v[:, 1] ** 2).sum(),
                          (v[:, 1] ** 3).sum() + (v[:, 0] ** 2 * v[:, 1]).sum()])
    c = np.linalg.solve([[suu, suv], [suv, svv]], rhs)
    r = float(np.sqrt((c ** 2).sum() + (suu + svv) / len(u)))
    return x0 + c, r


def fit(axis_mm: np.ndarray) -> dict:
    x = np.asarray(axis_mm, float)
    u = x - x.mean(0)
    _, _, vt = np.linalg.svd(u, full_matrices=False)
    p2 = u @ vt[:2].T                      # coordinates in the best-fit plane
    c, r = lsfit_circle(p2)
    res = np.linalg.norm(p2 - c, axis=1) - r
    chord = x[-1] - x[0]
    L = np.linalg.norm(chord)
    off = x - x[0]
    sag = np.linalg.norm(off - np.outer(off @ (chord / L), chord / L), axis=1).max()
    rmse = float(np.sqrt((res ** 2).mean()))
    return {"radius_mm": round(r, 1), "kappa_per_mm": round(1 / r, 6), "kappa_per_m": round(1000 / r, 3),
            "rmse_mm": round(rmse, 3), "chord_mm": round(float(L), 1), "sagitta_mm": round(float(sag), 2),
            "remark": "irregular axis: check (distance to circle > 1 mm)" if rmse > 1 else ""}


def from_folder(outdir: Path, names=None) -> list[dict]:
    outdir = Path(outdir)
    files = sorted(outdir.glob("*_axis.csv"))
    rows = []
    for f in files:
        name = f.name[: -len("_axis.csv")]
        if names and name not in names:
            continue
        x = np.loadtxt(f, delimiter=",")
        rows.append({"name": name, **fit(x)})
    return rows


def write(rows, path: Path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLS})


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 1
    out = Path(argv[0])
    rows = from_folder(out)
    write(rows, out / "incurvation.csv")
    print(f"{len(rows)} bones → {out / 'incurvation.csv'}")


if __name__ == "__main__":
    sys.exit(main())
