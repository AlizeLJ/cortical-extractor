"""Quality-control figures for an extraction result."""
from __future__ import annotations

import io

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def sections_figure(r, n_show=8):
    """Grid of cross-sections with the detected inner/outer contours."""
    n = len(r.slices)
    idx = np.linspace(0, n - 1, n_show).round().astype(int)
    cols = 4
    rows = int(np.ceil(n_show / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    R = r.slices.shape[1] / 2.0
    for ax, i in zip(np.ravel(axs), idx):
        ax.imshow(r.slices[i], cmap="gray", vmin=-500, vmax=2000, origin="upper")
        for b, c in ((r.outer[i], "#ff5a36"), (r.inner[i], "#2fb5ff")):
            pts = np.vstack([b, b[:1]]) + R
            ax.plot(pts[:, 0], pts[:, 1], c, lw=1.2)
        fl = getattr(r, "flags", None)
        if fl is None and getattr(r, "interpolated", None) is not None:
            fl = r.interpolated.astype(int)
        if fl is not None:
            for code, mk, col in ((1, "o", "#ffd400"), (2, "s", "#ff3df2"), (3, "x", "#ff8c00")):
                sel = fl[i] == code
                if sel.any():
                    q = r.outer[i][sel] + R
                    ax.plot(q[:, 0], q[:, 1], mk, ms=3, mfc="none", mec=col)
        pct = r.params.roi_start + (r.params.roi_end - r.params.roi_start) * i / max(n - 1, 1)
        ext = np.abs(r.outer[i]).max() + 6
        ax.set_xlim(R - ext, R + ext)
        ax.set_ylim(R + ext, R - ext)
        ax.set_title(f"{pct:.0%}  CA={r.ca[i, 1] - r.ca[i, 0]:.0f} mm²", fontsize=8)
        ax.axis("off")
    for ax in np.ravel(axs)[len(idx):]:
        ax.axis("off")
    fig.suptitle(r.setup.name + "   (red: outer, blue: inner; yellow ○ interpolated hole, "
                 "pink □ opening < 1 cm (thickness 0), orange × unreliable)", fontsize=8)
    fig.tight_layout()
    return fig


def thickness_map(r):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    im = ax.imshow(r.thickness.T, aspect="auto", cmap="viridis", origin="lower",
                   extent=[r.params.roi_start * 100, r.params.roi_end * 100, 0, 360])
    ax.set_xlabel("position along the axis (% proximal → distal)")
    ax.set_ylabel("angle (°)")
    fig.colorbar(im, ax=ax, label="cortical thickness (mm)")
    ax.set_title(r.setup.name, fontsize=10)
    fig.tight_layout()
    return fig


def to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return buf.getvalue()
