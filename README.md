# cortical-extractor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24732024.svg)](https://doi.org/10.5281/zenodo.24732024)

This project implements semiautomatic extraction of cortical bone from sets of CT scans. It is possible to replicate the segmentation and medial axis detection of [1] and [2] with this tool. Other steps like placing landmarks, 1D registration of extracted profiles from [1], PCA and graphing need to be performed using other tools.

Additional information can be found in [doc](doc/howto/howto.pdf).

## Requirements
This project uses .NET 8.0 and can be built using Visual Studio, without additional tools.

## References
[1] Dupej J, Lacoste Jeanson A, Pelikán J, Brůžek J. Semiautomatic extraction of cortical thickness and diaphyseal curvature from CT scans. Am J Phys Anthropol. 2017; 164: 868–876. https://doi.org/10.1002/ajpa.23315

[2] Bondioli L, Bayle P, Dean C, Mazurier A, Puymerail L, Ruff C, Stock JT, Volpato V, Zanolli C, Macchiarelli R. Technical note: Morphometric maps of long bone shafts and dental roots for imaging topographic thickness variation. Am J Phys Anthropol. 2010; 142:328-34.https://doi.org/10.1002/ajpa.21271

## Python version (cross-platform, with a local web interface)

The `python/` folder contains a re-implementation of CorticalExtract in Python, with a local web interface (Shiny for Python). It runs on macOS, Windows and Linux. It reads the same batch CSV and writes the same output files (`*_thickness.csv`, `*_axis.csv`, `*_CA.csv`, `*.inner.obj`, `*.outer.obj`), so results can still be used in [Diaphysator](https://diaphysator.shinyapps.io/maps/).

- **Legacy mode** reproduces the original algorithm. On the three example scans, mean thickness differences are 0.05–0.14 mm (r ≥ 0.991).
- **Robust mode** (default) is designed for scans containing several dry bones on a support:
  - search radius in mm and isotropic resampling of cross-sections;
  - selection of the bone that contains the axis, instead of the largest object;
  - hysteresis thresholding adapted to cortical density;
  - cleaning of outlying axis points;
  - local half-maximum-height edge search, so that a less dense band inside the cortex is not taken for the medullary cavity;
  - inner-edge spikes on single rays corrected where bone is continuous, and very poorly mineralised rays measured at half their own peak instead of being read as openings;
  - nothing real is smoothed or removed (porosity, canals, cracks, surface relief). Only openings through the whole cortex that are at least 10 mm wide and 10 mm long (e.g. aDNA sampling holes) are interpolated. Smaller openings keep thickness 0. Every value is coded in `*_flags.csv` (0 measured, 1 interpolated hole, 2 small opening, 3 unreliable);
  - per-section quality-control flags.
- **Fiji landmarks**: `.points` files can be imported directly, without writing the batch CSV by hand.
- **Diaphyseal curvature**: a least-squares circle is fitted to the medial axis (κ = 1/r). This is based on J. Dupej's `radius_medial_axis.R`, with the plane fitted by PCA (see `R/radius_medial_axis_corrige.R`).
- **Outputs**: `summary.csv` (one line per bone), `incurvation.csv`, and quality-control images in `qc/`.

**Getting started.** On macOS, double-click `python/lancer.command`. Otherwise:

```bash
cd python
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/shiny run --launch-browser app.py
```

To process a batch from the command line: `.venv/bin/python -m corticalx <batch.csv | landmarks folder> --out <results>`. Detailed documentation: [`python/README.md`](python/README.md). Differences from the original program, and two errors found in it: [`python/CHANGES.md`](python/CHANGES.md).

The Python version and its modifications were developed with the assistance of an AI coding assistant (Claude, Anthropic). They were checked against the original software and on test data.

If you use this software, please cite [1]. If you use the Python version, please also cite it:

Lacoste Jeanson A, Dupej J (2026). Cortical Extractor: Python version with a local web interface (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.24732025
