# Changes from the original CorticalExtract

This note summarises how the Python version (`corticalx`) differs from the original C# CorticalExtract (Dupej et al. 2017). 

## Why a new version

The original program failed on CT scans of dry archaeological bones scanned several at a time on a support, with voxels up to 1.55 mm. There were three causes:

1. The search radius was fixed at 60 **pixels** (~93 mm with these voxels). The search window held several neighbouring bones and the support.
2. Each section kept the **largest** bright component. The axis therefore jumped to a neighbouring bone or to the support, and the contours were never found (medullary area 0, outer radius = search radius).
3. A section with no bone shifted the axis by (−60, −60) pixels.

Two input problems also had to be solved: the HU offset of 16-bit big-endian exports (−33,792, not −1,000) and the voxel size of sagittal reformats (axes permuted).

## What is kept

Python reproduces the original algorithm as a **legacy** mode:

- sections resliced perpendicular to the landmark axis;
- axis refined from section centroids with Gaussian smoothing;
- rays cast from the section centre;
- inner and outer edges found by half-maximum height (HMH);
- prior threshold of 525 HU;
- the same output files (`*_thickness.csv`, `*_axis.csv`, `*_CA.csv`, `*.inner.obj`, `*.outer.obj`), so results still work in Diaphysator.


## Robust mode (default)

All changes below apply only in robust mode.

| Problem | Change |
| --- | --- |
| Axis jumps to a neighbouring bone or the support | Bone = the component that contains the axis (hysteresis threshold, morphological closing), not the largest one. Components touching the search window are excluded. Axis offsets are checked against a local linear trend, in two passes. |
| Search radius in pixels depends on voxel size | Search radius in mm (40 mm by default). |
| Section centre outside the medullary cavity (shaft ends) | The section is recentred on the bone centroid. |
| Anisotropic voxels stretch sections | Isotropic reslicing in mm. HMH windows are scaled by the voxel anisotropy, so they keep their original size in mm. |
| Poorly mineralised cortex: rays cross the cortex | Threshold lowered per section to half the median cortical density, when that is lower than 525 HU. |
| A less dense band inside the cortex is taken for the cavity | Local HMH: the half-maximum is searched next to the edge already found, not from the other side of the cortex. |
| Empty crack inside the cortex cuts the wall in two | When gaps total ≤ 1.5 mm along a ray, the inner edge is placed where bone begins from the centre, so both sides of the crack stay in the cortex. |
| A less dense layer lining the cavity pushes single rays outward (spikes) | When one ray's inner edge lies more than 1 mm outside its four neighbours, and bone is continuous up to that edge, the edge is placed where bone begins. Canals, cracks and steps shared by neighbouring rays are kept. |

On the three clinical example scans, robust mode differs from legacy mode (the re-implemented original algorithm) by 0.10–0.14 mm on average (r ≥ 0.992).

## Principle: measure what exists

Nothing real is smoothed or removed. Porosity, nutrient canals, cracks, crests and surface relief stay as found, which matters for studies of entheseal changes. A spike-removal filter exists but is off by default (`despike_mm = 0`), because it also removed real structures.

The only reconstruction is across **openings through the whole cortex** (rays that meet no wall):

- **Openings at least 10 mm wide around the section and 10 mm long along the axis** (sampling holes, large breaks): the inner edge is interpolated from the intact rays of the **same section**. Neighbouring sections are never used. The threshold is set with `hole_min_mm`.
- **Smaller openings** (cracks, small defects) keep a thickness of 0. The exception is a ray that still crosses bone of at least half the section threshold: that bone is measured at half the height of its own peak.
- **Rays at the edge of an opening** where the outer wall is found but not the inner one are treated as part of the opening, and are not used to interpolate it.
- **Openings an observer judges taphonomic** can be interpolated whatever their size, bone by bone (`--fill-all`).

**Unreliable sections are flagged, never rebuilt.** A section is unreliable when more than 20 % of its rays jump by more than 1 mm relative to neighbouring sections. Outlying rays are flagged too.

Every thickness value carries a code in `*_flags.csv`:

| Code | Meaning |
| --- | --- |
| 0 | Measured |
| 1 | Interpolated across an opening |
| 2 | Small opening (thickness 0) |
| 3 | Unreliable |

## Errors found in the original code

- **`Utils.ImputeCyclic`** (`src/Processing/Utils.cs`): the neighbour index is `i + radius` and ignores `idx`. Missing rays are therefore replaced by the mean of the first rays of the section instead of their own neighbours. Robust mode uses `idx + i`; legacy mode keeps the original behaviour, for comparison with published data.
- **`radius_medial_axis.R`** (curvature): the plane normal was taken from the coefficients of a regression z ~ x + y. This is only correct for some orientations of the bone. The corrected script (`R/radius_medial_axis_corrige.R`) fits the plane by principal components. On 80 femora, the correction changed the radius of curvature by 0.3 % in median, and by about a factor of two in one femur. The Python curvature agrees with the corrected R script within 0.01 %.

## Additions

- **Local web interface** (Shiny for Python), for macOS, Windows and Linux, plus a command line for large batches. Scans never leave the computer.
- **Fiji landmarks:** direct import of `.points` files (in voxels or mm), with a scan parameters table instead of a hand-written batch CSV. The interface offers example input files.
- **Input checks:**
  - file size against dimensions and format;
  - HU offset (detected from air, with a suggestion when the given offset looks wrong);
  - landmarks outside the volume;
  - voxel size of sagittal reformats, deduced from the axial scan.
- **Diaphyseal curvature** in every run: least-squares circle fitted to the refined medial axis, giving radius, κ, fit RMSE, chord and sagitta (`incurvation.csv`).
- **Quality control:**
  - `summary.csv` (one row per bone, with status and warnings);
  - cross-section images with contours and codes, and a thickness map per bone (`qc/`).

## Development

The Python version and its modifications were developed with the assistance of an AI coding assistant (Claude, Anthropic). Robust mode was compared with legacy mode on the three clinical examples, and its contours were reviewed on cross-sections, generated thickness maps, inner and outer surfaces of extracted diaphyses, datasets of cortical and medullary cavity areas by the observer.
