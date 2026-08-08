"""
Preview both ICESat-2 visualization candidates before deciding which to use
for Phase 3: raw ground-track points vs. binned grid overlay.

Run from patagonia-viz/scripts/ with patagonia-viz env active:
    conda activate patagonia-viz
    python preview_icesat2_options.py

EDIT ICESAT_DIR below if your candidate files live somewhere other than
patagonia-viz/data/.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ICESAT_DIR = DATA_DIR / "atl06_data_2022" # <-- edit if different

GRID_META_PATH = DATA_DIR / "grid_meta.json"
PRECAP_PATH = ICESAT_DIR / "points_2022_precap.parquet"
RGI_BINNED_PATH = ICESAT_DIR / "rgi_binned_clean_2022.parquet"

OUT_PNG = DATA_DIR / "icesat2_preview.png"

COLOR_RANGE = 50.0  # meters, matches the kriging residual color range for comparability


def main():
    with open(GRID_META_PATH) as f:
        meta = json.load(f)
    x_min, y_min = meta["x_min"], meta["y_min"]
    n_rows, n_cols, cell_size = meta["n_rows"], meta["n_cols"], meta["cell_size"]
    x_max = x_min + n_cols * cell_size
    y_max = y_min + n_rows * cell_size

    fig, axes = plt.subplots(1, 2, figsize=(16, 9))

    # --- Panel 1: raw ground-track points ---
    print("Loading points_2022_precap.parquet...")
    pts = pd.read_parquet(PRECAP_PATH, columns=["x_m", "y_m", "residual_corrected"])
    print(f"  {len(pts):,} points loaded")

    sc0 = axes[0].scatter(
        pts["x_m"], pts["y_m"], c=pts["residual_corrected"],
        cmap="RdBu_r", vmin=-COLOR_RANGE, vmax=COLOR_RANGE,
        s=0.3, alpha=0.5, linewidths=0,
    )
    axes[0].set_xlim(x_min, x_max)
    axes[0].set_ylim(y_min, y_max)
    axes[0].set_title(f"Raw ground-track points ({len(pts):,} pts)\npoints_2022_precap.parquet")
    axes[0].set_aspect("equal")
    axes[0].axis("off")

    # --- Panel 2: binned grid overlay ---
    print("Loading rgi_binned_clean_2022.parquet...")
    binned = pd.read_parquet(RGI_BINNED_PATH, columns=["x_center", "y_center", "mean"])
    print(f"  {len(binned):,} bins loaded")

    sc1 = axes[1].scatter(
        binned["x_center"], binned["y_center"], c=binned["mean"],
        cmap="RdBu_r", vmin=-COLOR_RANGE, vmax=COLOR_RANGE,
        s=1.5, alpha=0.8, linewidths=0,
    )
    axes[1].set_xlim(x_min, x_max)
    axes[1].set_ylim(y_min, y_max)
    axes[1].set_title(f"Binned grid overlay ({len(binned):,} cells, 50m)\nrgi_binned_clean_2022.parquet")
    axes[1].set_aspect("equal")
    axes[1].axis("off")

    fig.colorbar(sc1, ax=axes, shrink=0.6, label=f"residual (m), clipped at +/-{COLOR_RANGE:.0f}")
    plt.savefig(OUT_PNG, dpi=130, bbox_inches="tight")
    print(f"\nSaved preview: {OUT_PNG}")
    print(
        "\nLook for: does the left panel show visible linear satellite track "
        "streaks (a 'ground track' look), and does the right panel look more "
        "like a smooth/aggregated surface? That's the core visual trade-off "
        "between the two options."
    )


if __name__ == "__main__":
    main()
