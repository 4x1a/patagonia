"""
Phase 3 — Build ICESat-2 point overlay (rgi_binned_clean_2022.parquet)
positioned on the DEM surface, colored by the ICESat-2-measured residual
(the 'mean' column), in the same local coordinate system as positions.bin.

Run from patagonia-viz/scripts/ with patagonia-viz env active:
    conda activate patagonia-viz
    python build_icesat2_overlay.py

Expects:
    ../data/rgi_binned_clean_2022.parquet
    ../data/dem_resampled_100m.npy
    ../data/grid_meta.json
    ../data/mesh_meta.json   (for center_utm + vertical_exaggeration)

Outputs:
    ../data/icesat2_positions.bin   float32 [x, y, z] per point
    ../data/icesat2_colors.bin      float32 [r, g, b] per point
    ../data/icesat2_meta.json       point count + encoding notes
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.colors as mcolors

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BINNED_PATH = DATA_DIR / "atl06_data_2022" / "rgi_binned_clean_2022.parquet"
DEM_PATH = DATA_DIR / "dem_resampled_100m.npy"
GRID_META_PATH = DATA_DIR / "grid_meta.json"
MESH_META_PATH = DATA_DIR / "mesh_meta.json"

OUT_POSITIONS = DATA_DIR / "icesat2_positions.bin"
OUT_COLORS = DATA_DIR / "icesat2_colors.bin"
OUT_META = DATA_DIR / "icesat2_meta.json"

COLOR_RANGE = 25.0  # match terrain mesh's residual color range for visual consistency
HOVER_OFFSET_M = 8.0  # meters above terrain surface, pre-exaggeration, to avoid z-fighting
COLORMAP_NAME = "RdBu"  # red=negative(loss), blue=positive(growth) — matches terrain mesh


def main():
    with open(GRID_META_PATH) as f:
        grid_meta = json.load(f)
    with open(MESH_META_PATH) as f:
        mesh_meta = json.load(f)

    x_min, y_min = grid_meta["x_min"], grid_meta["y_min"]
    n_rows, n_cols, cell_size = grid_meta["n_rows"], grid_meta["n_cols"], grid_meta["cell_size"]
    y_max = y_min + n_rows * cell_size

    center_x = mesh_meta["center_utm"]["x"]
    center_y = mesh_meta["center_utm"]["y"]
    exaggeration = mesh_meta["vertical_exaggeration"]

    df = pd.read_parquet(BINNED_PATH, columns=["x_center", "y_center", "mean"])
    print(f"Loaded {len(df):,} binned ICESat-2 points")

    easting = df["x_center"].to_numpy()
    northing = df["y_center"].to_numpy()
    residual = df["mean"].to_numpy()

    # Vectorized nearest-cell lookup into the DEM grid
    col = np.round((easting - x_min) / cell_size).astype(int)
    row = np.round((y_max - northing) / cell_size).astype(int)

    in_bounds = (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols)
    print(f"Points outside DEM grid bounds: {(~in_bounds).sum():,} (dropped)")

    dem = np.load(DEM_PATH)
    elevation = np.full(len(df), np.nan)
    elevation[in_bounds] = dem[row[in_bounds], col[in_bounds]]

    valid = in_bounds & ~np.isnan(elevation)
    print(f"Points with valid DEM elevation: {valid.sum():,} / {len(df):,}")

    easting, northing, residual, elevation = (
        easting[valid], northing[valid], residual[valid], elevation[valid]
    )

    local_x = (easting - center_x).astype(np.float32)
    local_y = ((elevation + HOVER_OFFSET_M) * exaggeration).astype(np.float32)
    local_z = (-(northing - center_y)).astype(np.float32)

    positions = np.stack([local_x, local_y, local_z], axis=1).astype(np.float32)

    norm = mcolors.Normalize(vmin=-COLOR_RANGE, vmax=COLOR_RANGE, clip=True)
    cmap = mpl.colormaps[COLORMAP_NAME]
    colors = cmap(norm(residual))[:, :3].astype(np.float32)

    positions.tofile(OUT_POSITIONS)
    colors.tofile(OUT_COLORS)

    meta = {
        "point_count": int(len(positions)),
        "color_range_m": COLOR_RANGE,
        "colormap": COLORMAP_NAME,
        "hover_offset_m": HOVER_OFFSET_M,
        "vertical_exaggeration": exaggeration,
        "residual_range_m": [float(residual.min()), float(residual.max())],
        "source_file": "rgi_binned_clean_2022.parquet",
        "positions_dtype": "float32",
        "colors_dtype": "float32",
    }
    with open(OUT_META, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nWrote icesat2_positions.bin, icesat2_colors.bin, icesat2_meta.json to {DATA_DIR}")
    print(f"Point count: {meta['point_count']:,}")
    print(f"Residual range (this dataset, not clipped): {meta['residual_range_m']}")


if __name__ == "__main__":
    main()
