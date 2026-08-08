"""
Build the two additional surface layer variants:
  - Baseline DEM: same height as build_terrain_mesh.py's output, recolored
    by elevation instead of residual.
  - Final reconstructed surface: height = DEM + residual (the estimated
    actual 2022 ice surface), colored by that surface's own elevation.

Uses the EXACT same masking/loop order as build_terrain_mesh.py so vertex
indices line up identically — meaning indices.bin can be shared across all
three surface layers without regenerating it.

Run from patagonia-viz/scripts/ with patagonia-viz env active:
    conda activate patagonia-viz
    python build_surface_layers.py

Expects:
    ../data/dem_resampled_100m.npy
    ../data/residual_grid_northup.npy
    ../data/grid_meta.json
    ../data/mesh_meta.json   (for center_utm + vertical_exaggeration)

Outputs:
    ../data/positions_reconstructed.bin
    ../data/colors_dem_elevation.bin
    ../data/colors_reconstructed_elevation.bin
    ../data/surface_layers_meta.json
"""

import json
from pathlib import Path

import numpy as np
import matplotlib as mpl
import matplotlib.colors as mcolors

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEM_PATH = DATA_DIR / "dem_resampled_100m.npy"
RESIDUAL_PATH = DATA_DIR / "residual_grid_northup.npy"
GRID_META_PATH = DATA_DIR / "grid_meta.json"
MESH_META_PATH = DATA_DIR / "mesh_meta.json"

OUT_POSITIONS_RECON = DATA_DIR / "positions_reconstructed.bin"
OUT_COLORS_DEM = DATA_DIR / "colors_dem_elevation.bin"
OUT_COLORS_RECON = DATA_DIR / "colors_reconstructed_elevation.bin"
OUT_META = DATA_DIR / "surface_layers_meta.json"

ELEVATION_COLORMAP = "Blues_r"  # low elevation = blue, high elevation = white
RESIDUAL_CAP_M = 200.0  # clip extreme kriging outliers before adding to DEM —
                         # see Phase 2 outlier check: 99.99th pct was ~170m,
                         # but a handful of pixels reach into the tens of
                         # thousands from edge-of-support extrapolation artifacts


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

    dem = np.load(DEM_PATH)
    residual = np.load(RESIDUAL_PATH)
    valid = ~np.isnan(dem) & ~np.isnan(residual)
    print(f"Valid vertices: {valid.sum():,} / {valid.size:,} (must match build_terrain_mesh.py's count)")

    # --- Same loop order as build_terrain_mesh.py, to guarantee identical
    # vertex indexing with the existing indices.bin ---
    positions_recon = []
    dem_elevations = []
    recon_elevations = []
    n_clipped = 0

    for r in range(n_rows):
        for c in range(n_cols):
            if not valid[r, c]:
                continue
            easting = x_min + c * cell_size
            northing = y_max - r * cell_size
            dem_elev = dem[r, c]
            raw_residual = residual[r, c]
            clipped_residual = np.clip(raw_residual, -RESIDUAL_CAP_M, RESIDUAL_CAP_M)
            if clipped_residual != raw_residual:
                n_clipped += 1
            recon_elev = dem_elev + clipped_residual  # DEM + kriged change = estimated 2022 surface

            local_x = easting - center_x
            local_z = -(northing - center_y)

            positions_recon.append((local_x, recon_elev * exaggeration, local_z))
            dem_elevations.append(dem_elev)
            recon_elevations.append(recon_elev)

    print(f"Residual values clipped to +/-{RESIDUAL_CAP_M}m: {n_clipped:,} points "
          f"(prevents outlier kriging artifacts from distorting height/color)")

    positions_recon = np.array(positions_recon, dtype=np.float32)
    dem_elevations = np.array(dem_elevations)
    recon_elevations = np.array(recon_elevations)
    print(f"Total vertices: {len(positions_recon):,}")

    # --- Elevation-based colors for both baseline DEM and reconstructed surface ---
    # Both use the SAME shared normalization range (not each stretched to its
    # own min/max) so a given color represents the same absolute elevation
    # in meters on both layers — makes them directly comparable when toggling.
    cmap = mpl.colormaps[ELEVATION_COLORMAP]

    shared_min = float(min(np.nanmin(dem_elevations), np.nanmin(recon_elevations)))
    shared_max = float(max(np.nanmax(dem_elevations), np.nanmax(recon_elevations)))
    shared_norm = mcolors.Normalize(vmin=shared_min, vmax=shared_max)

    colors_dem = cmap(shared_norm(dem_elevations))[:, :3].astype(np.float32)
    colors_recon = cmap(shared_norm(recon_elevations))[:, :3].astype(np.float32)

    positions_recon.tofile(OUT_POSITIONS_RECON)
    colors_dem.tofile(OUT_COLORS_DEM)
    colors_recon.tofile(OUT_COLORS_RECON)

    meta = {
        "vertex_count": int(len(positions_recon)),
        "vertical_exaggeration": exaggeration,
        "colormap": ELEVATION_COLORMAP,
        "shared_elevation_range_m": [shared_min, shared_max],
        "dem_elevation_range_m": [float(dem_elevations.min()), float(dem_elevations.max())],
        "reconstructed_elevation_range_m": [float(recon_elevations.min()), float(recon_elevations.max())],
        "note": "colors_dem_elevation.bin and colors_reconstructed_elevation.bin both use "
                "shared_elevation_range_m as their normalization range (absolute meters), "
                "not their own individual min/max, so colors are directly comparable "
                "between the two layers. dem_elevation_range_m / reconstructed_elevation_range_m "
                "are the actual data ranges, kept for reference/legend labeling. "
                "Shares indices.bin and vertex ordering with build_terrain_mesh.py's output — "
                "do not regenerate one without the other, or vertex correspondence breaks.",
    }
    with open(OUT_META, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nWrote positions_reconstructed.bin, colors_dem_elevation.bin, "
          f"colors_reconstructed_elevation.bin, surface_layers_meta.json to {DATA_DIR}")
    print(f"DEM elevation range: {meta['dem_elevation_range_m']}")
    print(f"Reconstructed surface elevation range: {meta['reconstructed_elevation_range_m']}")


if __name__ == "__main__":
    main()
