"""Cortical Extractor — local web interface (Shiny for Python).

Run:  shiny run app.py --launch-browser
Scans stay on your disk: nothing is sent over the internet.
"""
from __future__ import annotations

import base64
import dataclasses
import io
import threading
import time
import zipfile
from pathlib import Path

import pandas as pd
from shiny import App, reactive, render, ui

from corticalx import batch, core, fiji, qc

HOME = str(Path.home())

# Example input files (invented values), offered as a download on the Data panel.
EXAMPLES = {
    "README.txt": """Example input files for Cortical Extractor (invented values, no real scan).

Folder layout for the "Fiji landmarks" option:

  my_study/
    scans_parametres.csv        scan parameters, one row per .raw volume
    landmarks/                  -> "Folder of .points landmark files"
      scan1_F01_d.points        landmarks of bone F01_d in scan1.raw
    raw/                        -> "Folder of .raw volumes"
      scan1.raw

scans_parametres.csv
  raw       file name of the volume
  width, height, slices   volume size in voxels (may be left empty: deduced from the file size)
  format    u16, u16b, i16, i16b, f32 or f32b (b = big endian)
  voxel_x, voxel_y, voxel_z   voxel size in mm (from the DICOM header or Fiji, Image > Properties)
  offset    value added to each voxel to obtain HU (may be left empty: detected from the air)
  A sagittal reformat of a scan (scan1_sagital.raw) may be left out: it is deduced from scan1.

scan1_F01_d.points
  Fiji Point List with three points, in this order: proximal, distal, orientation.
  File name = <raw file name without extension>_<bone name>.points
  Coordinates in voxels (uncalibrated image) or in mm (calibrated image).

example_batch.csv
  The alternative "Batch CSV file" option: one row per bone, landmarks in voxel indices.
""",
    "scans_parametres.csv": """raw,width,height,slices,format,voxel_x,voxel_y,voxel_z,offset
scan1.raw,512,512,3000,u16b,0.9766,0.9766,0.625,-33792
scan2.raw,,,,u16b,1.2207,1.2207,0.625,
""",
    "landmarks/scan1_F01_d.points": """<?xml version="1.0" encoding="UTF-8"?>
<namedpointset version="1.0">
  <pointworld set="true" name="proximal" x="256.0" y="250.0" z="1200.0"/>
  <pointworld set="true" name="distal" x="260.0" y="252.0" z="600.0"/>
  <pointworld set="true" name="orientation" x="240.0" y="280.0" z="1120.0"/>
</namedpointset>
""",
    "example_batch.csv": """scan1.raw,512,512,3000,u16b,0.9766,0.9766,0.625,-33792,256,250,1200,260,252,600,240,280,1120,F01_d_thickness.csv,F01_d_axis.csv,F01_d_CA.csv
""",
}


def examples_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in EXAMPLES.items():
            z.writestr(f"cortical_extractor_examples/{name}", text)
    return buf.getvalue()


def helpi(title: str, what: str, effect: str, change: str):
    """Small (?) button opening an explanation: what the parameter does, what it implies,
    what happens if it is changed."""
    body = ui.div(
        ui.p(ui.tags.b("What it does. "), what),
        ui.p(ui.tags.b("Implications. "), effect),
        ui.p(ui.tags.b("If you change it. "), change, class_="mb-0"),
        style="font-size:0.85rem")
    return ui.popover(ui.tags.span("?", class_="helpi", role="button", tabindex="0",
                                   **{"aria-label": f"Help: {title}"}),
                      body, title=title, placement="right")


def lab(text: str, *help_args):
    return ui.span(text, " ", helpi(text, *help_args))


HELP_CSS = ui.tags.style("""
.helpi{display:inline-flex;align-items:center;justify-content:center;width:1.1em;height:1.1em;
 border-radius:50%;border:1px solid currentColor;font-size:.72em;font-weight:600;cursor:pointer;
 opacity:.6;vertical-align:.1em}
.helpi:hover,.helpi:focus{opacity:1}
.popover{max-width:360px}
.path-row .form-group{margin-bottom:.25rem}
.path-row .browse-btn{margin-bottom:.8rem}
.mode-box{font-size:.82rem;border-left:3px solid var(--bs-primary);padding:.3rem .6rem;margin-bottom:.6rem}
.subhead{font-size:.8rem;text-transform:uppercase;letter-spacing:.04em;opacity:.7;margin:.8rem 0 .3rem}
/* ---- Theme: layout modelled on Diaphysator (Bootstrap Sandstone), orange palette ---- */
:root{
 --ce-orange:#e07b2e; --ce-orange-dark:#b9581c; --ce-orange-light:#fbe9db;
 --ce-ink:#3e3f3a; --ce-sand:#f8f5f0; --ce-line:#dfd7ca;
 --bs-primary:#e07b2e; --bs-primary-rgb:224,123,46; --bs-link-color:#b9581c; --bs-link-hover-color:#8f4214;
 --bs-body-color:#3e3f3a; --bs-body-font-family:Roboto,"Helvetica Neue",Helvetica,Arial,sans-serif;
 --bs-body-font-size:14px; --bs-border-color:#dfd7ca;
}
body{font-family:var(--bs-body-font-family);color:var(--ce-ink);font-size:14px;background:#fff}
/* title bar: logo + name, no coloured bar */
.bslib-page-sidebar>.navbar{background:#fff !important;border:0;box-shadow:none;padding:.6rem 1rem .2rem}
.bslib-page-title{font-size:1.75rem;font-weight:400;color:var(--ce-ink);display:flex;align-items:center;gap:.5rem}
.ce-logo{width:40px;height:40px;flex:none}
.ce-sub{font-size:.8rem;color:#8e8c84;font-weight:400;margin-left:.4rem}
/* side panel = Diaphysator well */
.bslib-sidebar-layout{--_sidebar-bg:var(--ce-sand) !important;border:0 !important}
.bslib-sidebar-layout>.sidebar{background:var(--ce-sand) !important;border:1px solid var(--ce-line) !important;border-radius:4px;margin:.5rem}
.sidebar h5{font-size:1.45rem;font-weight:400;margin:.4rem 0 .6rem;color:var(--ce-ink)}
.sidebar hr{border-color:var(--ce-line);opacity:1}
.form-label,.control-label,.shiny-input-container>label{font-weight:700;color:var(--ce-ink)}
.shiny-input-radiogroup .shiny-options-group label,.checkbox label{font-weight:400}
.form-control,.form-select,.selectize-input{border-color:var(--ce-line);border-radius:4px}
.form-control:focus,.form-select:focus{border-color:var(--ce-orange);box-shadow:0 0 0 .2rem rgba(224,123,46,.2)}
.form-check-input:checked{background-color:var(--ce-orange);border-color:var(--ce-orange)}
.form-check-input:focus{box-shadow:0 0 0 .2rem rgba(224,123,46,.25);border-color:var(--ce-orange)}
/* buttons: dark, uppercase, small (Diaphysator); primary in orange */
.btn{background:var(--ce-ink);color:#fff;border:1px solid var(--ce-ink);text-transform:uppercase;font-size:11px;
 font-weight:500;letter-spacing:.02em;border-radius:4px;padding:.55rem .9rem}
.btn:hover,.btn:focus{background:#2b2c28;color:#fff;border-color:#2b2c28}
.btn-sm{padding:.4rem .7rem;font-size:10.5px}
.btn-primary{background:var(--ce-orange);border-color:var(--ce-orange)}
.btn-primary:hover,.btn-primary:focus{background:var(--ce-orange-dark);border-color:var(--ce-orange-dark)}
.btn-outline-secondary{background:#fff;color:var(--ce-ink);border-color:var(--ce-line)}
.btn-outline-secondary:hover{background:var(--ce-orange-light);color:var(--ce-ink);border-color:var(--ce-orange)}
.btn-outline-danger{background:#fff;color:#b23b2e;border-color:#e3b3ad}
.btn-outline-danger:hover{background:#b23b2e;color:#fff;border-color:#b23b2e}
.browse-btn{background:var(--ce-ink);color:#fff;border-color:var(--ce-ink)}
.btn.disabled{opacity:.55}
/* tabs: filled orange, uppercase (Diaphysator's tabs are mustard) */
.card{border:0;box-shadow:none}
.card-header{background:#fff;border-bottom:3px solid var(--ce-orange);padding-bottom:0}
.nav-tabs{border-bottom:0;gap:3px}
.nav-tabs .nav-link{background:var(--ce-orange);color:#fff;border:0;border-radius:4px 4px 0 0;text-transform:uppercase;
 font-size:11px;font-weight:700;letter-spacing:.02em;padding:.75rem 1rem}
.nav-tabs .nav-link:hover{background:var(--ce-orange-dark);color:#fff}
.nav-tabs .nav-link.active{background:var(--ce-orange-dark);color:#fff}
.card-body h3,.card-body h4{font-weight:400}
/* slider, progress, popovers, help markers */
.irs--shiny .irs-bar{background:var(--ce-orange);border-color:var(--ce-orange)}
.irs--shiny .irs-from,.irs--shiny .irs-to,.irs--shiny .irs-single{background:var(--ce-orange)}
.irs--shiny .irs-handle{border-color:var(--ce-orange-dark)}
.progress-bar{background:var(--ce-orange)}
.popover-header{background:var(--ce-orange-light);color:var(--ce-ink);font-weight:700}
.helpi{color:var(--ce-orange-dark);opacity:.85}
.mode-box{border-left-color:var(--ce-orange);background:#fff}
.subhead{color:var(--ce-orange-dark);opacity:1;font-weight:700}
.alert-success{background:#eef5ea;border-color:#cfe2c6;color:#3d5a2f}
.alert-warning{background:var(--ce-orange-light);border-color:#f1c8a6;color:#7a3a10}
table{font-size:13px}
""")

# Landmark definitions tested so far (observer's definitions). Three points per bone, in this order.
LANDMARKS = [
    {"Bone": "Femur",
     "Proximal": "Most inferior point on the superior surface of the femoral neck",
     "Distal": "Most inferior point on the inferior surface that separates the two femoral epicondyles (intercondylar notch)",
     "Orientation": "Most medial and superior point of the lesser trochanter",
     "Tested": "Published [1, 2]; also 169 dry archaeological femora with this version, robust mode, region 20–70 %"},
    {"Bone": "Humerus",
     "Proximal": "Tip of the humeral head, most proximal point",
     "Distal": "Most distal point between trochlea and capitulum (alternative if this fails: most distal point of the trochlea)",
     "Orientation": "Most medial point of the medial epicondyle",
     "Tested": "3 dry archaeological humeri, robust mode, region 20–70 %: first test"},
    {"Bone": "Tibia",
     "Proximal": "Most superior point of the intercondylar eminence (“spines”)",
     "Distal": "Midpoint of the inferior articular surface",
     "Orientation": "Most distal point of the medial malleolus",
     "Tested": "Published [1, 2]"},
]


def path_input(id: str, label, placeholder: str = "", kind: str = "folder"):
    """Text field with a Browse… button that opens the system file dialog."""
    return ui.div(
        ui.input_text(id, label, placeholder=placeholder, width="100%"),
        ui.input_action_button(f"browse_{id}", "Browse…", class_="btn-sm btn-outline-secondary browse-btn"),
        class_="path-row", **{"data-kind": kind})


PATHS = {"points_dir": "folder", "raw_dir": "folder", "scans_csv": "file", "folder": "folder", "outdir": "folder"}


def pick_path(kind: str = "folder", prompt: str = "Choose a folder") -> str | None:
    """Native file/folder dialog, opened by the local server (the page runs on this computer).
    macOS: AppleScript; Windows/Linux: Tk. Returns None if cancelled."""
    import subprocess
    import sys
    try:
        if sys.platform == "darwin":
            what = "choose folder" if kind == "folder" else "choose file"
            r = subprocess.run(["osascript", "-e", "tell me to activate",
                                "-e", f'POSIX path of ({what} with prompt "{prompt}")'],
                               capture_output=True, text=True)
        else:
            code = ("import tkinter as t, tkinter.filedialog as f; w=t.Tk(); w.withdraw(); "
                    "w.attributes('-topmost', True); "
                    + ("print(f.askdirectory(title=%r))" if kind == "folder" else "print(f.askopenfilename(title=%r))")
                    % prompt)
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    except Exception:
        return None
    p = r.stdout.strip()
    return p.rstrip("/") if r.returncode == 0 and p else None


# Logo: a diaphyseal cross-section (cortex with an off-centre medullary cavity), drawn here.
LOGO = ui.HTML(
    '<svg class="ce-logo" viewBox="0 0 40 40" aria-hidden="true">'
    '<ellipse cx="20" cy="20" rx="17" ry="15.5" fill="#e07b2e"/>'
    '<ellipse cx="22" cy="21" rx="8.5" ry="7.5" fill="#fff"/>'
    '<path d="M6 13 A17 15.5 0 0 1 20 4.5" stroke="#b9581c" stroke-width="3" fill="none" stroke-linecap="round"/>'
    '</svg>')

app_ui = ui.page_sidebar(
    ui.sidebar(
        ui.h5("1. Data"),
        ui.input_radio_buttons("source", None, {"fiji": "Fiji landmarks (.points)", "csv": "Batch CSV file"},
                               selected="fiji", inline=True),
        ui.panel_conditional(
            "input.source === 'fiji'",
            path_input("points_dir", "Folder of .points landmark files", "…/landmarks"),
            path_input("raw_dir", "Folder of .raw volumes", "…/raw"),
            path_input("scans_csv", "Scan parameters table (voxel size, offset). Leave empty to use scans_parametres.csv next to the landmarks folder (see the example files)", "", kind="file"),
            ui.input_action_button("load_fiji", "Load landmarks", class_="btn-sm"),
        ),
        ui.panel_conditional(
            "input.source === 'csv'",
            path_input("folder", "Folder with the batch CSV and the .raw volumes", "…/my_batch"),
            ui.input_action_button("scan", "Find CSV files", class_="btn-sm"),
            ui.input_select("csv", "CSV file", choices=[]),
        ),
        ui.download_button("dl_examples", "Download example input files (.zip)", class_="btn-sm btn-outline-secondary"),
        path_input("outdir", "Where to save the results (folder location). Empty = a folder named “out” "
                   "next to the landmarks folder (or inside the batch folder)"),
        ui.hr(),
        ui.h5("2. Parameters"),
        ui.input_radio_buttons("mode", lab("Extraction mode",
            "Chooses between the two existing algorithms. Original = CorticalExtract as published "
            "(Dupej et al. 2017), re-implemented. Robust = the same method, adapted to dry bones scanned "
            "several at a time on a support.",
            "Original mode reproduces published results and suits clinical scans of a single bone with soft "
            "tissue. Robust mode keeps the bone that contains the axis (not the largest object), searches in mm, "
            "lowers the threshold for poorly mineralised cortex, codes every value (0 measured, 1 interpolated, "
            "2 small opening, 3 unreliable) and never rebuilds a section from its neighbours.",
            "Results of the two modes are not interchangeable: use one mode for a whole series. On the three "
            "clinical examples they differ by 0.10–0.14 mm on average (r ≥ 0.992)."),
            {"robust": "Robust (dry bones, several bones per scan)",
             "legacy": "Original (Dupej et al. 2017)"}, selected="robust"),
        ui.panel_conditional("input.mode === 'legacy'", ui.div(
            "Original algorithm, faithful to the C# program, including its known quirks (kept to compare with "
            "published data). Robust-only options are hidden.", class_="mode-box")),
        ui.panel_conditional("input.mode === 'robust'", ui.div(
            "Default mode. Measures what exists: nothing real is smoothed or removed; only openings through the "
            "whole cortex are reconstructed.", class_="mode-box")),

        ui.div("Parameters of the original program", class_="subhead"),
        ui.input_numeric("threshold", lab("Prior threshold (HU)",
            "Density separating bone from soft tissue and air (PriorThreshold, 525 HU by default). Used for the "
            "first segmentation of each section and to find both cortical edges along each ray.",
            "The final edges are placed by half-maximum height (HMH) around this first estimate, so the result "
            "depends only moderately on it. In robust mode it is lowered automatically, section by section, to "
            "half the median cortical density when the cortex is poorly mineralised.",
            "Higher: thin or porous cortex may be missed (rays pass through it). Lower: low-density material "
            "touching the bone (soft tissue, sediment, support) can be taken for bone. Keep 525 unless the "
            "scan is not calibrated in HU."), 525),
        ui.input_checkbox("hmh", lab("Half-maximum-height edges (HMH)",
            "UseHmh. Each edge is placed where density falls to halfway between the cortical peak and the "
            "background next to it, instead of at the fixed threshold.",
            "HMH corrects the partial-volume blur of the scanner, so thickness does not depend on the threshold "
            "or on the scanner sharpness. It does not decide what is bone: material of intermediate density "
            "resting on the surface can still be included.",
            "Unchecked: edges at the fixed threshold, thickness then depends on the threshold. Keep it checked "
            "(default) except to reproduce a threshold-only analysis."), True),
        ui.input_numeric("median", lab("Median filter radius (voxels)",
            "MedianFilterRadius. 3D median filter applied to the volume before extraction (1 = 3×3×3).",
            "Removes noise and isolated bright or dark voxels while keeping edges sharper than a mean filter.",
            "0: no filtering, noisier edges. 2–3: smoother edges, small pores and thin structures disappear, "
            "slower. Keep 1 for comparability with published data."), 1, min=0, max=3),
        ui.input_select("axis", lab("Medial axis",
            "AxisDetection. How the axis of the diaphysis is built between the proximal and distal landmarks.",
            "Landmarks only: straight line. Raw centroids: centre of the bone in each section. Fitted line: "
            "straight line through the centroids. Smoothed centroids (default): centroids smoothed with a "
            "Gaussian, follows the curvature without following noise.",
            "The axis sets the section planes and the curvature. A straight axis (landmarks or fitted line) "
            "gives oblique sections in curved bones and no curvature; raw centroids follow noise."),
            {"gaussian": "Smoothed centroids (Gaussian)", "centroids": "Raw centroids",
             "linear": "Fitted line", "landmarks": "Landmarks only"}),
        ui.panel_conditional("input.axis === 'gaussian'",
            ui.input_numeric("bw", lab("Gaussian smoothing bandwidth",
                "AxisGaussianBandwidth. Width of the Gaussian smoothing of the axis, in sections (not mm).",
                "3 by default: smooths over about ±3 sections.",
                "Larger: straighter axis, less sensitive to the shape of the bone. Smaller: follows the bone more "
                "closely, but also follows noise."), 3.0, step=0.5)),
        ui.input_numeric("rays", lab("Number of rays",
            "NumRays. Number of equally spaced directions around each section along which the edges are found.",
            "= number of columns of *_thickness.csv (50 by default, every 7.2°).",
            "More rays: finer map around the section, slower. Diaphysator and the published protocol expect 50; "
            "change it only for your own analyses."), 50),
        ui.input_numeric("slices", lab("Number of sections",
            "NumSlices. Number of cross-sections along the region of the axis.",
            "= number of rows of *_thickness.csv (100 by default).",
            "More sections: finer map along the shaft, slower; spacing depends on bone length. Diaphysator "
            "expects 100."), 100),
        ui.input_slider("roi", lab("Region of the axis (proximal → distal)",
            "BoneRoiStart / BoneRoiEnd. Part of the proximal–distal landmark axis that is sectioned, as a fraction "
            "of its length (original default 0.2–0.8).",
            "Near the ends the cortex thins and the metaphysis begins: in dry femora extraction became "
            "unreliable beyond about 72 %, so 20–70 % is used here.",
            "The region must be the same for every bone of a study, and must match the portion declared in "
            "Diaphysator (“Considered diaphyseal portion”)."),
            0, 1, value=(0.2, 0.7), step=0.05),
        ui.panel_conditional("input.mode === 'legacy'",
            ui.input_numeric("radius_px", lab("Search radius (pixels)",
                "MaxBoneRadius. Radius around the axis, in pixels, where the bone is searched in each section.",
                "In pixels, so its size in mm depends on the voxel size (60 px ≈ 59 mm at 0.98 mm, 93 mm at 1.55 mm).",
                "Too small: the cortex is cut off. Too large: neighbouring bones or the support enter the window "
                "and the original algorithm may follow them."), 60, min=10, max=200)),

        ui.panel_conditional("input.mode === 'robust'",
            ui.div("Robust mode only", class_="subhead"),
            ui.input_numeric("radius_mm", lab("Search radius (mm)",
                "Same role as the search radius of the original program, but in mm, so it does not depend on "
                "the voxel size.",
                "40 mm covers the diaphysis of adult femora, tibiae and humeri.",
                "Too small: the outer edge is cut off (thickness underestimated on wide bones). Too large: more "
                "neighbouring objects in the window (they are excluded, but it is slower)."),
                40, min=10, max=120),
            ui.input_numeric("axis_thr", lab("Axis threshold (HU)",
                "Density used to find the bone in each section and its centroid, which refines the medial axis.",
                "400 HU by default; components touching the window edge are excluded.",
                "Lower it only if poorly mineralised bones are lost (warnings “no bone”); raising it "
                "may break thin cortices into pieces."), 400),
            ui.input_numeric("hole_min", lab("Minimum opening to interpolate (mm)",
                "Openings through the whole cortex at least this wide around the section and this long along the "
                "axis (sampling holes, large breaks) are interpolated from the intact rays of the same section "
                "(code 1).",
                "Smaller openings (cracks, small defects) keep a thickness of 0 (code 2), except rays that still "
                "cross faint bone, measured at half their own peak. Neighbouring sections are never used.",
                "Lower: more openings rebuilt rather than measured as 0. 0 = interpolate every opening (as for "
                "taphonomic bones below). Higher: only very large holes are rebuilt."), 10, min=0, step=1),
            ui.input_numeric("despike", lab("Spike filter (mm, 0 = off)",
                "Removes isolated contour spikes larger than this value and rebuilds them from neighbouring rays "
                "and sections.",
                "Off by default: it also removed real structures (crests, canals, entheses), which goes against "
                "measuring what exists.",
                "Only for exploratory runs; values are then coded 1 (interpolated). Report it if used."),
                0, min=0, step=0.5),
            ui.input_text_area("fill_all", lab("Bones with taphonomic openings",
                "Names of bones (one per line or comma-separated, e.g. F01_d) whose openings an observer judged "
                "taphonomic.",
                "For these bones every opening is interpolated, whatever its size (minimum opening = 0).",
                "Decide bone by bone from the images (Visual check tab) and keep the list with the results."),
                "", rows=2, placeholder="F01_d, F07_i"),
        ),
        ui.p(ui.tags.small("Not available in this version: RefineEndpoints (endpoint refinement) and DebugAll "
                           "(replaced by the Visual check tab).", class_="text-muted")),
        width=340,
    ),
    HELP_CSS,
    ui.navset_card_tab(
        ui.nav_panel(
            "Batch",
            ui.output_ui("fiji_panel"),
            ui.output_ui("batch_info"),
            ui.output_data_frame("batch_table"),
            ui.div(
                ui.input_action_button("run_all", "Run whole batch", class_="btn-primary"),
                ui.input_action_button("run_sel", "Test selected row", class_="ms-2"),
                ui.input_action_button("stop", "Stop", class_="btn-outline-danger ms-2"),
                class_="my-2",
            ),
            ui.output_ui("progress"),
        ),
        ui.nav_panel(
            "Visual check",
            ui.input_select("qc_name", "Bone", choices=[]),
            ui.output_ui("qc_warn"),
            ui.output_ui("qc_images"),
        ),
        ui.nav_panel(
            "Results",
            ui.output_data_frame("summary"),
            ui.download_button("dl", "Download all results (.zip)", class_="mt-2"),
            ui.p(ui.tags.small(
                "Files written for each bone: *_thickness.csv (thickness, sections × rays), "
                "*_flags.csv (0 measured, 1 interpolated opening, 2 small opening = thickness 0, 3 unreliable), "
                "*_axis.csv (medial axis), *_CA.csv (medullary and total area), inner and outer .obj meshes. "
                "Same formats as the original software, usable in Diaphysator. "
                "summary.csv and incurvation.csv cover the whole batch."),
                class_="mt-2"),
        ),
        ui.nav_panel(
            "Landmarks",
            ui.p("Three points per bone, placed in Fiji and saved in a .points file in this order: proximal, distal, "
                 "orientation. Proximal and distal define the axis and the 0–100 % scale of the region; the "
                 "orientation point sets the angular position of ray 0, so it must be anatomically equivalent "
                 "in every bone of a series."),
            ui.output_data_frame("landmark_table"),
            ui.p(ui.tags.small("Definitions used and tested so far. Keep the same definitions for all bones of a "
                               "study; report them in the methods."), class_="mt-2"),
            ui.tags.ol(
                ui.tags.li("Lacoste Jeanson A, Santos F, Villa C, Banner J, Brůžek J (2018). Architecture of the femoral "
                           "and tibial diaphyses in relation to body mass and composition: Research from whole-body CT "
                           "scans of adult humans. American Journal of Physical Anthropology 167(4): 813–826. ",
                           ui.a("doi:10.1002/ajpa.23713", href="https://doi.org/10.1002/ajpa.23713", target="_blank")),
                ui.tags.li("Santos F, Lacoste Jeanson A (2019). Diaphysator: An online application for the exhaustive "
                           "cartography and user-friendly statistical analysis of long bone diaphyses. American Journal "
                           "of Physical Anthropology 169(2): 377–384. ",
                           ui.a("doi:10.1002/ajpa.23835", href="https://doi.org/10.1002/ajpa.23835", target="_blank")),
                style="font-size:.85rem"),
        ),
        ui.nav_panel(
            "Help",
            ui.markdown("""
**Fiji landmarks.** Save the three points of each bone in a `.points` file, in this order: proximal, distal, orientation.
Name it `<raw file name without extension>_<bone name>.points`, e.g. `scan1_F01_d.points`.
Voxel size and offset of each scan go in the scan parameters table (`scans_parametres.csv`), which can be edited on the Batch tab.

**Batch CSV format** (one row per bone, separator `,` or `;`, a header row is allowed):

`file.raw, width, height, n_slices, format, voxel_x, voxel_y, voxel_z, offset_HU,
prox_x, prox_y, prox_z, dist_x, dist_y, dist_z, orient_x, orient_y, orient_z,
name_thickness.csv, name_axis.csv, name_CA.csv`

* format: `u16`, `u16b`, `i16`, `i16b`, `f32`, `f32b` (`b` = big endian)
* landmarks in **voxel indices** (not mm)
* offset: value added to each voxel to obtain HU (e.g. −1000, −32768 or −33792 depending on the export; the program checks it and suggests one if it looks wrong)

### Original and robust modes

Both modes share the algorithm of Dupej et al. (2017): sections resliced perpendicular to the landmark axis,
axis refined from section centroids, rays cast from the section centre, edges found by half-maximum height,
the same parameters and defaults, and the same output files. They differ only in the steps below.

| Step | Original | Robust (default) |
|---|---|---|
| Search radius | In pixels (60): its size in mm depends on the voxel size | In mm (40) |
| Which object is the bone | The largest bright object in the window: may be a neighbouring bone or the support | The object that contains the axis; objects touching the window edge excluded |
| Section centre | Kept even if it jumps; a section with no bone shifts the axis | Centres off the local trend of the axis rejected and interpolated; sections recentred on the bone at the shaft ends |
| Pixels | Anisotropic voxels stretch the sections | Isotropic reslicing in mm; edge windows scaled to keep their size in mm |
| Poorly mineralised cortex | Fixed threshold: rays may pass through the cortex | Threshold lowered per section to half the median cortical density |
| Less dense band inside the cortex | May be taken for the cavity | Local half-maximum: searched next to the edge already found |
| Crack inside the cortex | Cuts the wall in two | Gaps ≤ 1.5 mm along a ray stay in the cortex |
| Inner-edge spike on a single ray | Kept | Moved to where bone begins, if bone is continuous up to it |
| Opening through the whole cortex | Missing rays filled from the first rays of the section (bug in `ImputeCyclic`, kept for comparison) | ≥ 10 mm wide and long: interpolated from the same section (code 1); smaller: thickness 0 (code 2), or measured at half its own peak if the ray still crosses faint bone |
| Unreliable sections | Not detected | Flagged (code 3), never rebuilt |
| Value codes (`*_flags.csv`) | All 0 | 0 measured, 1 interpolated, 2 small opening, 3 unreliable |

Nothing real is smoothed or removed in robust mode (porosity, canals, cracks, crests, surface relief).
Use one mode for a whole series. On the three clinical examples, robust mode differs from original mode by
0.10–0.14 mm on average (r ≥ 0.992). Details: `CHANGES.md`.
"""),
        ),
    ),
    title=ui.span(LOGO, "Extractor", ui.span("cortical thickness from CT scans", class_="ce-sub")),
    window_title="Extractor",
    fillable=False,
)


class Job:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.stop = False
        self.msg = ""
        self.done = 0
        self.total = 0
        self.rows: list[dict] = []
        self.results: dict[str, core.Result] = {}
        self.version = 0


def server(input, output, session):
    job = Job()
    tick = reactive.value(0)

    @reactive.effect
    @reactive.event(input.scan)
    def _scan():
        d = Path(input.folder().strip()).expanduser()
        if not d.is_dir():
            ui.notification_show(f"Folder not found: {d}", type="error")
            return
        csvs = sorted(p.name for p in d.glob("*.csv") if not p.name.startswith("._"))
        ui.update_select("csv", choices=csvs, selected=csvs[0] if csvs else None)
        if not csvs:
            ui.notification_show("No CSV file in this folder.", type="warning")

    def _make_browse(field: str, kind: str):
        @reactive.effect
        @reactive.event(input[f"browse_{field}"])
        def _browse():
            p = pick_path(kind, "Choose a file" if kind == "file" else "Choose a folder")
            if p:
                ui.update_text(field, value=p)

    for _f, _k in PATHS.items():
        _make_browse(_f, _k)

    def base() -> Path:
        if input.source() == "fiji":
            return Path(input.raw_dir().strip()).expanduser()
        return Path(input.folder().strip()).expanduser()

    def scans_path() -> Path:
        s = input.scans_csv().strip()
        return Path(s).expanduser() if s else Path(input.points_dir().strip()).expanduser().parent / "scans_parametres.csv"

    def outdir() -> Path:
        o = input.outdir().strip()
        if o:
            return Path(o).expanduser()
        if input.source() == "fiji":
            return Path(input.points_dir().strip()).expanduser().parent / "out"
        return base() / "out"

    fiji_state = reactive.value(None)  # (setups, report, scans, notes)

    def load_fiji():
        pdir = Path(input.points_dir().strip()).expanduser()
        rdir = base()
        if not pdir.is_dir() or not rdir.is_dir():
            ui.notification_show("Landmarks folder or .raw folder not found.", type="error")
            return
        try:
            fiji_state.set(fiji.build_batch(pdir, rdir, scans_path()))
        except Exception as e:
            ui.notification_show(f"Import failed: {e}", type="error")

    @reactive.effect
    @reactive.event(input.load_fiji)
    def _load_fiji():
        load_fiji()

    @reactive.effect
    @reactive.event(input.save_scans)
    def _save_scans():
        df = scans_table.data_view()
        clean = lambda v: "" if v is None or pd.isna(v) or str(v) in ("None", "nan") else v
        scans = fiji.read_scans(scans_path())  # keep scans that are not shown here
        scans.update({Path(str(r["raw"])).stem: {c: clean(r.get(c)) for c in fiji.SCAN_COLS}
                      for r in df.to_dict("records")})
        fiji.write_scans(scans_path(), scans)
        ui.notification_show(f"Parameters saved to {scans_path()}", type="message")
        load_fiji()

    @render.ui
    def fiji_panel():
        st = fiji_state()
        if input.source() != "fiji" or st is None:
            return None
        _, rep_rows, scans, notes = st
        n_ok = sum(r["status"] == "ok" for r in rep_rows)
        return ui.div(
            ui.h6("Scan parameters (one row per .raw; double-click a cell to edit it)"),
            ui.output_data_frame("scans_table"),
            ui.input_action_button("save_scans", "Save and reload", class_="btn-sm my-2"),
            ui.h6(f"Landmarks: {n_ok} bones ready, {len(rep_rows) - n_ok} excluded"),
            ui.output_data_frame("import_report"),
            ui.hr(),
        )

    @render.data_frame
    def scans_table():
        st = fiji_state()
        if st is None:
            return pd.DataFrame()
        _, _, scans, notes = st
        rows = [{**{c: scans[k].get(c, "") for c in fiji.SCAN_COLS}, "remarks": "; ".join(notes.get(k, []))}
                for k in sorted(scans)]
        return render.DataGrid(pd.DataFrame(rows).astype(str), editable=True, width="100%")

    @render.data_frame
    def import_report():
        st = fiji_state()
        if st is None:
            return pd.DataFrame()
        df = pd.DataFrame(st[1])
        df = pd.concat([df[df.status != "ok"], df[df.status == "ok"]])
        return render.DataGrid(df, width="100%", height="260px", filters=True)

    @reactive.calc
    def setups():
        if input.source() == "fiji":
            st = fiji_state()
            return st[0] if st else []
        if not input.csv():
            return []
        try:
            return core.parse_batch(base() / input.csv())
        except Exception as e:
            ui.notification_show(f"Could not read the CSV: {e}", type="error")
            return []

    def params() -> core.Params:
        return core.Params(
            mode=input.mode(), max_bone_radius_mm=float(input.radius_mm()),
            max_bone_radius=float(input.radius_px()), prior_threshold=float(input.threshold()),
            axis_threshold=float(input.axis_thr()), use_hmh=bool(input.hmh()),
            axis_detection=input.axis(), axis_bandwidth=float(input.bw()),
            num_rays=int(input.rays()), num_slices=int(input.slices()),
            roi_start=float(input.roi()[0]), roi_end=float(input.roi()[1]),
            median_radius=int(input.median()), hole_min_mm=float(input.hole_min()),
            despike_mm=float(input.despike()))

    def fill_all() -> set[str]:
        if input.mode() != "robust":
            return set()
        return {x.strip() for x in input.fill_all().replace(",", "\n").split() if x.strip()}

    @render.data_frame
    def landmark_table():
        return render.DataGrid(pd.DataFrame(LANDMARKS), width="100%")

    @render.ui
    def batch_info():
        S = setups()
        if not S:
            return ui.p("Enter the folder of .points landmarks and the folder of .raw volumes, then click “Load landmarks” "
                        "(or choose “Batch CSV file”).")
        return ui.p(f"{len(S)} bones in the batch. Results written to: {outdir()}")

    @render.data_frame
    def batch_table():
        S = setups()
        rows = []
        for s in S:
            pb = core.check_setup(s, base())
            rows.append({"name": s.name, "raw": s.raw, "dims": f"{s.width}×{s.height}×{s.slices}",
                         "format": s.fmt, "voxel (mm)": "×".join(f"{v:g}" for v in s.vox),
                         "offset": s.offset, "check": "ok" if not pb else "; ".join(pb)})
        return render.DataGrid(pd.DataFrame(rows), selection_mode="row", width="100%")

    def worker(items, p, out, fill=frozenset()):
        out.mkdir(parents=True, exist_ok=True)
        (out / "parameters.json").write_text(pd.Series(p.to_dict()).to_json(indent=2))
        if fill:
            (out / "taphonomic_openings.csv").write_text("bone\n" + "\n".join(sorted(fill)) + "\n")
        fiji.write_batch(items, out / "lot_utilise.csv")  # trace of exactly what was run
        for k, s in enumerate(items, 1):
            if job.stop:
                job.msg = "Stopped."
                break
            job.msg = f"[{k}/{len(items)}] {s.name}: starting"

            def prog(f, m, k=k, s=s):
                job.msg = f"[{k}/{len(items)}] {s.name}: {m}"

            pb = core.check_setup(s, base_path)
            if pb:
                row = {"name": s.name, "status": "error", "warnings": "; ".join(pb)}
            else:
                try:
                    ps = dataclasses.replace(p, hole_min_mm=0.0) if s.name in fill else p
                    r, row = batch.run_one(s, base_path, out, ps, prog)
                    job.results[s.name] = r
                except Exception as e:
                    row = {"name": s.name, "status": "error", "warnings": repr(e)}
            with job.lock:
                job.rows = [x for x in job.rows if x["name"] != s.name] + [row]
                job.done = k
                job.version += 1
            batch.write_summary(job.rows, out)
        else:
            batch.curvature.write(batch.curvature.from_folder(out), out / "incurvation.csv")
            job.msg = "Done."
        job.running = False
        job.version += 1

    base_path = Path(".")

    def start(items):
        nonlocal base_path
        if job.running:
            ui.notification_show("A batch is already running.", type="warning")
            return
        if not items:
            ui.notification_show("Nothing to process.", type="warning")
            return
        base_path = base()
        job.running, job.stop, job.done, job.total = True, False, 0, len(items)
        threading.Thread(target=worker, args=(items, params(), outdir(), frozenset(fill_all())), daemon=True).start()

    @reactive.effect
    @reactive.event(input.run_all)
    def _run_all():
        start(setups())

    @reactive.effect
    @reactive.event(input.run_sel)
    def _run_sel():
        sel = batch_table.cell_selection()["rows"]
        S = setups()
        if not sel:
            ui.notification_show("Select a row in the table.", type="warning")
            return
        start([S[i] for i in sel])

    @reactive.effect
    @reactive.event(input.stop)
    def _stop():
        job.stop = True

    @reactive.effect
    def _poll():
        reactive.invalidate_later(0.7)
        if tick.get() != job.version:
            tick.set(job.version)

    @render.ui
    def progress():
        reactive.invalidate_later(0.7)
        if not job.total:
            return None
        pct = int(100 * job.done / job.total)
        return ui.div(
            ui.div(ui.div(style=f"width:{pct}%", class_="progress-bar"), class_="progress mb-1"),
            ui.tags.small(job.msg))

    @reactive.effect
    def _qc_choices():
        tick.get()
        names = [r["name"] for r in job.rows if r.get("status") not in ("erreur", "error")]
        cur = input.qc_name()
        ui.update_select("qc_name", choices=names, selected=cur if cur in names else (names[-1] if names else None))

    @render.data_frame
    def summary():
        tick.get()
        if not job.rows:
            return pd.DataFrame({"": ["No results yet."]})
        df = pd.DataFrame(job.rows).reindex(columns=batch.SUMMARY_COLS)
        return render.DataGrid(df, width="100%", filters=True)

    @render.ui
    def qc_warn():
        tick.get()
        n = input.qc_name()
        row = next((r for r in job.rows if r["name"] == n), None)
        if not row:
            return None
        if row.get("warnings"):
            return ui.div("⚠ " + row["warnings"], class_="alert alert-warning py-2")
        return ui.div("No automatic warning. Still check the contours visually.",
                      class_="alert alert-success py-2")

    @render.ui
    def qc_images():
        tick.get()
        n = input.qc_name()
        if not n:
            return ui.p("Run a batch to see the detected contours.")
        imgs = []
        for suf in ("sections", "thickness"):
            f = outdir() / "qc" / f"{n}_{suf}.png"
            if f.exists():
                b64 = base64.b64encode(f.read_bytes()).decode()
                imgs.append(ui.img(src=f"data:image/png;base64,{b64}", style="max-width:100%"))
        return ui.div(*imgs)

    @render.download(filename="cortical_extractor_examples.zip")
    def dl_examples():
        yield examples_zip()

    @render.download(filename=lambda: f"cortical_extract_{time.strftime('%Y%m%d_%H%M')}.zip")
    def dl():
        out = outdir()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in out.rglob("*"):
                if f.is_file() and not f.name.startswith("._"):
                    z.write(f, f.relative_to(out))
        yield buf.getvalue()


app = App(app_ui, server)
