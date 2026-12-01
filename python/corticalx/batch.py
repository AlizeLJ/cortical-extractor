"""Batch processing shared by the command line and the web app."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import core, curvature, fiji, qc

SUMMARY_COLS = ["name", "status", "thickness_median_mm", "thickness_min_mm", "thickness_max_mm",
                "TA_50_mm2", "MA_50_mm2", "CA_50_mm2", "axis_length_mm", "curvature_radius_mm", "kappa_per_m", "curvature_rmse_mm", "warnings", "notes", "seconds"]


def summarize(r: core.Result, seconds: float) -> dict:
    n = len(r.ca)
    mid = n // 2
    a = r.axis * np.asarray(r.setup.vox)
    cv = curvature.fit(a)
    return {
        "name": r.setup.name,
        "status": "check" if r.warnings else "ok",
        "thickness_median_mm": round(float(np.median(r.thickness)), 3),
        "thickness_min_mm": round(float(r.thickness.min()), 3),
        "thickness_max_mm": round(float(r.thickness.max()), 3),
        "TA_50_mm2": round(float(r.ca[mid, 1]), 1),
        "MA_50_mm2": round(float(r.ca[mid, 0]), 1),
        "CA_50_mm2": round(float(r.ca[mid, 1] - r.ca[mid, 0]), 1),
        "axis_length_mm": round(float(np.linalg.norm(np.diff(a, axis=0), axis=1).sum()), 1),
        "curvature_radius_mm": cv["radius_mm"],
        "kappa_per_m": cv["kappa_per_m"],
        "curvature_rmse_mm": cv["rmse_mm"],
        "warnings": " | ".join(r.warnings),
        "notes": " | ".join(r.info),
        "seconds": round(seconds, 1),
    }


def run_one(s: core.Setup, base: Path, outdir: Path, p: core.Params, progress=lambda f, m: None):
    t = time.time()
    r = core.extract(s, base, p, progress)
    core.save(r, outdir)
    qdir = outdir / "qc"
    qdir.mkdir(exist_ok=True)
    (qdir / f"{s.name}_sections.png").write_bytes(qc.to_png(qc.sections_figure(r)))
    (qdir / f"{s.name}_thickness.png").write_bytes(qc.to_png(qc.thickness_map(r)))
    return r, summarize(r, time.time() - t)


def write_summary(rows, outdir: Path):
    import csv
    with open(outdir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLS)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in SUMMARY_COLS})


def main(argv=None):
    ap = argparse.ArgumentParser(description="Cortical extraction of long-bone diaphyses (CorticalExtract, Python version)")
    ap.add_argument("batch", help="batch CSV file, or folder of Fiji landmarks (.points)")
    ap.add_argument("--tables", nargs="*", default=[], help="landmark CSV tables in addition to the .points files")
    ap.add_argument("--scans", help="scan parameters table (default: scans_parametres.csv next to the landmarks folder)")
    ap.add_argument("--raw-dir", help="folder of .raw volumes (default: folder of the CSV)")
    ap.add_argument("--out", help="output folder (default: <folder of the CSV>/out)")
    ap.add_argument("--mode", choices=["robust", "legacy"], default="robust")
    ap.add_argument("--radius-mm", type=float, default=40.0, help="search radius in mm (robust mode)")
    ap.add_argument("--threshold", type=float, default=525.0)
    ap.add_argument("--rays", type=int, default=50)
    ap.add_argument("--slices", type=int, default=100)
    ap.add_argument("--roi", type=float, nargs=2, default=[0.2, 0.8])
    ap.add_argument("--only", nargs="*", help="process only these names")
    ap.add_argument("--fill-all", nargs="*", default=[],
                    help="bones whose openings are all taphonomic: they are all interpolated "
                         "(code 1), whatever their size. Names, or a .csv/.txt file (one name per line, "
                         "or a column 'bone' or 'os')")
    a = ap.parse_args(argv)

    batch = Path(a.batch)
    base = Path(a.raw_dir) if a.raw_dir else batch.parent
    out = Path(a.out) if a.out else batch.parent / "out"
    out.mkdir(parents=True, exist_ok=True)
    p = core.Params(mode=a.mode, max_bone_radius_mm=a.radius_mm, prior_threshold=a.threshold,
                    num_rays=a.rays, num_slices=a.slices, roi_start=a.roi[0], roi_end=a.roi[1])
    (out / "parameters.json").write_text(json.dumps(p.to_dict(), indent=2))

    if batch.is_dir():
        scans = Path(a.scans) if a.scans else batch.parent / "scans_parametres.csv"
        if not a.out:
            out = batch.parent / "out"
            out.mkdir(parents=True, exist_ok=True)
        setups, report, _, notes = fiji.build_batch(batch, base, scans, a.tables)
        for r in report:
            if r["status"] != "ok":
                print(f"excluded: {r['file']} — {r['remarks']}")
        fiji.write_batch(setups, out / "lot_utilise.csv")
    else:
        setups = core.parse_batch(batch)
    fill_all = set()
    for x in a.fill_all:
        if Path(x).is_file():
            import csv
            with open(x, newline="", encoding="utf-8") as f:
                rd = list(csv.reader(f))
            hdr = next((h for h in ("bone", "os") if rd and h in rd[0]), None)
            col = rd[0].index(hdr) if hdr else 0
            fill_all |= {r[col].strip() for r in rd[1 if hdr else 0:] if r and r[col].strip()}
        else:
            fill_all.add(x)
    rows = []
    if a.only:
        setups = [s for s in setups if s.name in a.only]
        # keep the other bones already in summary.csv: only the re-run lines are replaced
        old = out / "summary.csv"
        if old.exists():
            import csv
            with open(old, newline="", encoding="utf-8") as f:
                rows = [r for r in csv.DictReader(f) if r.get("name") not in a.only]
    for k, s in enumerate(setups, 1):
        probs = core.check_setup(s, base)
        if probs:
            print(f"[{k}/{len(setups)}] {s.name}: ERROR — " + "; ".join(probs))
            rows.append({"name": s.name, "status": "error", "warnings": "; ".join(probs)})
            continue
        try:
            ps = dataclasses.replace(p, hole_min_mm=0.0) if s.name in fill_all else p
            _, row = run_one(s, base, out, ps)
            if s.name in fill_all:
                row["notes"] = "all openings interpolated (taphonomic alteration)" + (
                    " | " + row["notes"] if row["notes"] else "")
            rows.append(row)
            print(f"[{k}/{len(setups)}] {s.name}: {row['status']}  median thickness {row['thickness_median_mm']} mm"
                  + (f"  ({row['warnings']})" if row["warnings"] else ""))
        except Exception as e:  # keep going with the rest of the batch
            traceback.print_exc()
            rows.append({"name": s.name, "status": "error", "warnings": repr(e)})
        write_summary(rows, out)
    curvature.write(curvature.from_folder(out), out / "incurvation.csv")
    print(f"Done. Results in {out}")


if __name__ == "__main__":
    sys.exit(main())
