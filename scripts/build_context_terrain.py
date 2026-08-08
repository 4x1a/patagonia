"""
Build a background "context terrain" mesh from the full DEM extent
surrounding the icefield — real peaks/mountains visible from the Lago Grey
viewpoint, rendered as plain elevation-colored terrain (not the residual
overlay), at a coarser resolution since it's just visual context.

Excludes the icefield's own kriging-grid footprint so this mesh doesn't
overlap/z-fight with build_terrain_mesh.py's output — the two are meant to
sit side by side in the same scene.

Run from patagonia-viz/scripts/ with patagonia-viz env active:
    conda activate patagonia-viz
    python build_context_terrain.py

Expects:
    ../data/spi_full_dem_utm.tif
    ../data/grid_meta.json
    ../data/mesh_meta.json   (for center_utm + vertical_exaggeration, so this
                              mesh aligns exactly with the existing icefield
                              mesh in the same scene)

Outputs:
    ../data/context_positions.bin
    ../data/context_indices.bin
    ../data/context_colors.bin
    ../data/context_meta.json
"""

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
import matplotlib as mpl
import matplotlib.colors as mcolors

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEM_PATH = DATA_DIR / "spi_full_dem_utm.tif"
GRID_META_PATH = DATA_DIR / "grid_meta.json"
MESH_META_PATH = DATA_DIR / "mesh_meta.json"

OUT_POSITIONS = DATA_DIR / "context_positions.bin"
OUT_INDICES = DATA_DIR / "context_indices.bin"
OUT_COLORS = DATA_DIR / "context_colors.bin"
OUT_META = DATA_DIR / "context_meta.json"

MARGIN_M = 20000       # how far beyond the icefield footprint to extend (meters)
CONTEXT_RESOLUTION_M = 200  # coarser than the icefield's 100m — just visual context
ELEVATION_COLORMAP = "gist_earth"


def main():
    with open(GRID_META_PATH) as f:
        grid_meta = json.load(f)
    with open(MESH_META_PATH) as f:
        mesh_meta = json.load(f)

    kx_min, ky_min = grid_meta["x_min"], grid_meta["y_min"]
    kn_rows, kn_cols, kcell = grid_meta["n_rows"], grid_meta["n_cols"], grid_meta["cell_size"]
    kx_max = kx_min + kn_cols * kcell
    ky_max = ky_min + kn_rows * kcell

    center_x = mesh_meta["center_utm"]["x"]
    center_y = mesh_meta["center_utm"]["y"]
    exaggeration = mesh_meta["vertical_exaggeration"]

    with rasterio.open(DEM_PATH) as src:
        dem_bounds = src.bounds
        dem_crs = src.crs

        # Expand icefield bbox by MARGIN_M, clipped to actual DEM extent
        ctx_x_min = max(kx_min - MARGIN_M, dem_bounds.left)
        ctx_x_max = min(kx_max + MARGIN_M, dem_bounds.right)
        ctx_y_min = max(ky_min - MARGIN_M, dem_bounds.bottom)
        ctx_y_max = min(ky_max + MARGIN_M, dem_bounds.top)

        ctx_n_cols = int((ctx_x_max - ctx_x_min) / CONTEXT_RESOLUTION_M)
        ctx_n_rows = int((ctx_y_max - ctx_y_min) / CONTEXT_RESOLUTION_M)
        print(f"Context grid: {ctx_n_rows} x {ctx_n_cols} at {CONTEXT_RESOLUTION_M}m")

        target_transform = from_origin(ctx_x_min, ctx_y_max, CONTEXT_RESOLUTION_M, CONTEXT_RESOLUTION_M)
        dest = np.full((ctx_n_rows, ctx_n_cols), np.nan, dtype=np.float32)

        reproject(
            source=rasterio.band(src, 1),
            destination=dest,
            src_transform=src.transform,
            src_crs=dem_crs,
            dst_transform=target_transform,
            dst_crs=dem_crs,
            resampling=Resampling.max,  # preserves sharp peaks (e.g. Torres del Paine spires)
                                         # rather than flattening them toward the neighborhood mean
            dst_nodata=np.nan,
        )

    dem = dest
    n_rows, n_cols = dem.shape

    # Mask out the icefield's ACTUAL footprint (not just its bounding
    # rectangle) to avoid overlapping/z-fighting with the icefield mesh,
    # while still filling in the non-glacier terrain within that rectangle
    # as background. Reuses the same valid mask build_terrain_mesh.py uses.
    icefield_dem = np.load(DATA_DIR / "dem_resampled_100m.npy")
    icefield_residual = np.load(DATA_DIR / "residual_grid_northup.npy")
    icefield_valid = ~np.isnan(icefield_dem) & ~np.isnan(icefield_residual)

    row_idx, col_idx = np.meshgrid(np.arange(n_rows), np.arange(n_cols), indexing="ij")
    cell_x = ctx_x_min + col_idx * CONTEXT_RESOLUTION_M
    cell_y = ctx_y_max - row_idx * CONTEXT_RESOLUTION_M

    # Nearest-cell lookup into the icefield's 100m grid for each context cell
    ice_col = np.round((cell_x - kx_min) / kcell).astype(int)
    ice_row = np.round((ky_max - cell_y) / kcell).astype(int)
    in_ice_bounds = (ice_row >= 0) & (ice_row < kn_rows) & (ice_col >= 0) & (ice_col < kn_cols)

    inside_icefield = np.zeros((n_rows, n_cols), dtype=bool)
    inside_icefield[in_ice_bounds] = icefield_valid[ice_row[in_ice_bounds], ice_col[in_ice_bounds]]

    dem_masked = np.where(inside_icefield, np.nan, dem)

    valid = ~np.isnan(dem_masked)
    print(f"Valid context vertices (excluding icefield footprint): {valid.sum():,} / {valid.size:,}")

    # --- Build vertices ---
    vertex_index_map = np.full((n_rows, n_cols), -1, dtype=np.int64)
    positions = []
    elevations = []

    for r in range(n_rows):
        for c in range(n_cols):
            if not valid[r, c]:
                continue
            easting = ctx_x_min + c * CONTEXT_RESOLUTION_M
            northing = ctx_y_max - r * CONTEXT_RESOLUTION_M
            elevation = dem_masked[r, c]

            local_x = easting - center_x
            local_y = elevation * exaggeration
            local_z = -(northing - center_y)

            vertex_index_map[r, c] = len(positions)
            positions.append((local_x, local_y, local_z))
            elevations.append(elevation)

    positions = np.array(positions, dtype=np.float32)
    elevations = np.array(elevations)
    print(f"Total context vertices: {len(positions):,}")

    # --- Colors from elevation (not residual — this is background terrain) ---
    norm = mcolors.Normalize(vmin=np.nanmin(elevations), vmax=np.nanmax(elevations))
    cmap = mpl.colormaps[ELEVATION_COLORMAP]
    colors = cmap(norm(elevations))[:, :3].astype(np.float32)

    # --- Faces ---
    indices = []
    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            i00 = vertex_index_map[r, c]
            i01 = vertex_index_map[r, c + 1]
            i10 = vertex_index_map[r + 1, c]
            i11 = vertex_index_map[r + 1, c + 1]
            if i00 == -1 or i01 == -1 or i10 == -1 or i11 == -1:
                continue
            indices.extend([i00, i10, i01])
            indices.extend([i10, i11, i01])

    indices = np.array(indices, dtype=np.uint32)
    print(f"Total context triangles: {len(indices) // 3:,}")

    positions.tofile(OUT_POSITIONS)
    indices.tofile(OUT_INDICES)
    colors.tofile(OUT_COLORS)

    meta = {
        "vertex_count": int(len(positions)),
        "triangle_count": int(len(indices) // 3),
        "resolution_m": CONTEXT_RESOLUTION_M,
        "margin_m": MARGIN_M,
        "vertical_exaggeration": exaggeration,
        "colormap": ELEVATION_COLORMAP,
        "elevation_range_m": [float(np.nanmin(elevations)), float(np.nanmax(elevations))],
    }
    with open(OUT_META, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nWrote context_positions.bin, context_indices.bin, context_colors.bin, context_meta.json to {DATA_DIR}")
    print(
        "\nIf this feels too dense/slow in the browser once loaded, the "
        "easiest lever is CONTEXT_RESOLUTION_M — try 300 or 400 to cut the "
        "vertex count further without losing the recognizable peak shapes."
    )


if __name__ == "__main__":
    main()
