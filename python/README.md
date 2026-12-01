# Cortical Extractor — Python version (macOS / Windows / Linux)

A port of CorticalExtract (Dupej et al. 2017, *AJPA* 164:868–876) with a local web interface.
It reads the **same batch CSV** and writes the **same output files**
(`*_thickness.csv`, `*_axis.csv`, `*_CA.csv`, `*.inner.obj`, `*.outer.obj`), so results
can still be used in Diaphysator.

## Starting the interface

* **macOS**: double-click `lancer.command`. The first time, installation takes a few minutes. Then the browser opens at <http://localhost:8765>.
  If macOS blocks the file: right-click → Open.
* Or in a terminal:

```bash
cd ".../cortical-extractor-master/python"
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/shiny run --launch-browser app.py
```

The scans never leave the computer: the application runs locally.
The interface offers a set of example input files (button “Download example input files”).

## Command line (for hundreds of bones)

```bash
.venv/bin/python -m corticalx /path/batch.csv --out /path/results
```

The program also writes `summary.csv`, with one line per bone giving its status and warnings, and a `qc/` folder with, for each bone, cross-sections with their contours and a thickness map. An error on one bone does not stop the batch.

## Why the original software failed on dry-bone scans

These are dry bones scanned several at a time on a support, with pixels of up to 1.55 mm:

1. The search radius was fixed at 60 **pixels**, i.e. ~93 mm here. The window then held 4 to 5 neighbouring bones and the support.
2. Axis recentring chose the **largest object** in the section, often another bone or the support. The axis then left the bone, and the contours were never found: medullary area = 0 and outer radius = maximum radius in the failed outputs.
3. A section with no bone shifted the axis by (−60, −60) pixels.

## “Robust” mode (default) and “original” mode

Robust mode keeps the same method (rays, half-maximum height, thickness, areas) and adds:

- a search radius in **mm** (40 mm by default);
- selection of the bone **that contains the axis**; objects touching the edge of the window are excluded;
- a bone threshold adapted to cortical density, which separates the bone from the support;
- rejection of outlying section centres, with a second pass;
- an edge search by half-maximum height next to the edge, and the handling of openings described below (“Principle: measure what exists”);
- a fix for an index error of the original when replacing missing rays.

On the 3 clinical example scans, robust mode gives the same thickness as the original mode: mean difference 0.10–0.14 mm, r ≥ 0.992.
Original mode remains available for comparison with published data.

**Always check the contours visually** in the “Visual check” tab or in `qc/`.

## Points checked on dry-bone scans (several bones on a support)

- **Offset of u16b exports: −33792, not −1000.** Air is ~32,795 in the file and out-of-field padding 30,768. With −33792, air falls at −1000 HU and padding at −3024 HU (the standard value).
  The program checks the offset of each row and suggests one if the CSV value looks wrong.
- **`*_sagital.raw` files** are the same volume with permuted axes. Their voxels are therefore
  `1.5527, 0.625, 1.5527` (x, y, z), not `1, 1, 1`.
- **The support does not need to be removed.** On a femur tested with and without the support, thickness differs by 0.03 mm on average.
- **End of the diaphysis (> ~72 %):** the straight line between the landmarks leaves the cavity because of the curvature, and the cortex becomes thin. Doubtful sections are flagged section by section. To avoid the problem, restrict the region to 20–70 % (`--roi 0.2 0.7`).

## No hand-written CSV: direct import of Fiji landmarks

1. In Fiji, save the 3 points of each bone in a `.points` file (Point List XML), in this order: **proximal, distal, orientation**.
   Name the file `<raw file name without extension>_<bone name>.points`, e.g. `scan1_F01_d.points` or `scan1_sagital_F02_g.points`.
   Coordinates can be in voxels (uncalibrated image) or in mm (calibrated image): the program converts them.
2. Once per scan, fill in its row in `scans_parametres.csv`, placed in the folder that contains the landmarks folder (dimensions, format, voxel size).
   - Dimensions are deduced from the file size.
   - The offset is detected automatically.
   - `*_sagital` scans are deduced from their axial version.
   This table can also be edited in the interface (double-click a cell, then “Save and reload”).
3. In the interface, choose “Fiji landmarks”, give the folder of `.points` files and the folder of `.raw` volumes, then click “Load landmarks”.
   Incomplete bones (fewer than 3 points), duplicates and scans with unknown voxel size are excluded, with the reason.

From the command line:

```bash
.venv/bin/python -m corticalx ".../landmarks" --raw-dir ".../raw" --roi 0.2 0.7
```

The batch actually processed is saved in `lot_utilise.csv`, in the same format as the batch CSV.

## Principle: measure what exists

The program does not erase or smooth any real structure: porosity, nutrient canal, cracks, crests and relief of the outer surface (useful for the study of entheseal changes). There is one exception: wide openings through the whole cortex.

- **Contour edges (local half-maximum).** The half-maximum threshold is searched next to the edge found, not from the other side of the cortex. A less dense band of cortex is therefore no longer taken for the medullary cavity. On the 3 clinical examples, the difference with the original method stays ≤ 0.14 mm (r ≥ 0.992).
- **Empty crack inside the cortex.** The inner contour is placed where bone begins, going out from the centre: both sides of the crack stay in the cortex.
- **Openings through the cortex** (the ray meets no wall):
  - at least **1 cm wide around the section AND 1 cm long along the axis** (aDNA sampling hole, large break): thickness is interpolated from the intact rays of the same section. The threshold is set with `hole_min_mm`;
  - smaller (crack, small defect): thickness is 0, which is what exists, and the outer surface is carried across the opening;
  - rays at the edge of an opening where the outer wall is found but not the inner wall belong to the opening: they are not used to interpolate it;
  - bones whose openings are taphonomic alterations (observer's decision, bone by bone): the `--fill-all` option (names, or a file with a `bone` or `os` column) interpolates all of them, whatever their size. The `notes` column of `summary.csv` says so.
- **Unreliable sections** (more than 20 % of rays jump compared with the neighbouring sections: contour lost in a neighbouring object or in the cavity) and outlying rays: flagged only, never modified.

For each bone, `*_flags.csv` has the same layout as `*_thickness.csv`:
`0` = measured value, `1` = interpolated hole ≥ 1 cm, `2` = small opening (thickness 0), `3` = unreliable, to exclude or check.
`*_interpolated.csv` is 1 where `*_flags.csv` is 1. On the control images: yellow ○ = 1, pink □ = 2, orange × = 3.
A spike filter, off by default (`despike_mm = 0`), can be turned on for other uses. It modifies the contours, contrary to the principle above.

## Curvature

At the end of each batch, `incurvation.csv` is written in the results folder. The same values are also in `summary.csv` (columns `curvature_radius_mm`, `kappa_per_m` and `curvature_rmse_mm`).
The method is that of `radius_medial_axis.R`: a plane is fitted to the medial axis (ROI part, in mm), the axis is projected on this plane, then a circle is fitted by least squares.
- `radius_mm`: radius of curvature; `kappa_per_mm` = 1/r; `kappa_per_m` = 1000/r.
- `rmse_mm`: mean distance between the axis and the circle. Above 1 mm, the axis is irregular and the result should be checked.
- `chord_mm` and `sagitta_mm`: chord between the two ends of the axis, and sagitta (maximum distance of the axis to this chord).

Correction to the original R script: the plane is fitted by PCA. The former version gave wrong radii for some bone orientations. The corrected R version is in `../R/radius_medial_axis_corrige.R`.
To recompute curvature on an existing folder: `python -m corticalx.curvature <folder>`.
