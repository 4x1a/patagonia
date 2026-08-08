"""
Phase 2 — Build terrain mesh: real DEM elevation for height, kriged
residual for color-only overlay.

Run from patagonia-viz/scripts/ with patagonia-viz env active:
    conda activate patagonia-viz
    python build_terrain_mesh.py

Expects (from Phase 1):
    ../data/dem_resampled_100m.npy       (n_rows, n_cols) float32, north-up
    ../data/residual_grid_northup.npy    (n_rows, n_cols) float32, north-up
    ../data/grid_meta.json               x_min, y_min, cell_size, n_rows, n_cols

Outputs:
    ../data/positions.bin   float32, [x, y, z] per vertex, local meters
    ../data/indices.bin     uint32, triangle indices
    ../data/colors.bin      float32, [r, g, b] per vertex, 0-1 range
    ../data/mesh_meta.json  stats + encoding notes for the viewer

Coordinate convention (documented explicitly since this replaces the old
mesh_meta.json content):
    local X = easting  - center_x   (meters east of grid center)
    local Y = elevation * VERTICAL_EXAGGERATION   (up)
    local Z = -(northing - center_y)  (meters, negated so +north = -Z,
                                        standard Three.js "forward" convention)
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

OUT_POSITIONS = DATA_DIR / "positions.bin"
OUT_INDICES = DATA_DIR / "indices.bin"
OUT_COLORS = DATA_DIR / "colors.bin"
OUT_MESH_META = DATA_DIR / "mesh_meta.json"

VERTICAL_EXAGGERATION = 2.0
RESIDUAL_COLOR_RANGE = 50.0  # +/- meters mapped to full colormap range
COLORMAP_NAME = "RdBu_r"  # matches earlier blue=loss, red=gain scheme


def main():
    with open(GRID_META_PATH) as f:
        meta = json.load(f)

    x_min = meta["x_min"]
    y_min = meta["y_min"]
    n_rows = meta["n_rows"]
    n_cols = meta["n_cols"]
    cell_size = meta["cell_size"]
    y_max = y_min + n_rows * cell_size

    dem = np.load(DEM_PATH)
    residual = np.load(RESIDUAL_PATH)

    assert dem.shape == (n_rows, n_cols), f"DEM shape {dem.shape} != expected {(n_rows, n_cols)}"
    assert residual.shape == (n_rows, n_cols), f"Residual shape {residual.shape} != expected {(n_rows, n_cols)}"

    valid = ~np.isnan(dem) & ~np.isnan(residual)
    print(f"Valid vertex count: {valid.sum()} / {valid.size} ({100 * valid.sum() / valid.size:.1f}%)")

    center_x = x_min + (n_cols * cell_size) / 2
    center_y = y_min + (n_rows * cell_size) / 2

    # --- Vertex positions (only for valid cells, but keep a full-size index
    # map so we can look up vertex indices when building triangles) ---
    vertex_index_map = np.full((n_rows, n_cols), -1, dtype=np.int64)
    positions = []

    for r in range(n_rows):
        for c in range(n_cols):
            if not valid[r, c]:
                continue
            easting = x_min + c * cell_size
            northing = y_max - r * cell_size
            elevation = dem[r, c]

            local_x = easting - center_x
            local_y = elevation * VERTICAL_EXAGGERATION
            local_z = -(northing - center_y)

            vertex_index_map[r, c] = len(positions)
            positions.append((local_x, local_y, local_z))

    positions = np.array(positions, dtype=np.float32)
    print(f"Total vertices: {len(positions)}")

    # --- Vertex colors from residual, mapped through diverging colormap ---
    norm = mcolors.Normalize(vmin=-RESIDUAL_COLOR_RANGE, vmax=RESIDUAL_COLOR_RANGE, clip=True)
    cmap = mpl.colormaps[COLORMAP_NAME]

    colors = np.zeros((len(positions), 3), dtype=np.float32)
    idx = 0
    for r in range(n_rows):
        for c in range(n_cols):
            if not valid[r, c]:
                continue
            rgba = cmap(norm(residual[r, c]))
            colors[idx] = rgba[:3]
            idx += 1

    # --- Triangle indices: only where all 4 corners of a cell are valid ---
    indices = []
    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            i00 = vertex_index_map[r, c]
            i01 = vertex_index_map[r, c + 1]
            i10 = vertex_index_map[r + 1, c]
            i11 = vertex_index_map[r + 1, c + 1]
            if i00 == -1 or i01 == -1 or i10 == -1 or i11 == -1:
                continue
            # two triangles per quad
            indices.extend([i00, i10, i01])
            indices.extend([i10, i11, i01])

    indices = np.array(indices, dtype=np.uint32)
    print(f"Total triangles: {len(indices) // 3}")

    positions.tofile(OUT_POSITIONS)
    indices.tofile(OUT_INDICES)
    colors.tofile(OUT_COLORS)

    mesh_meta = {
        "vertex_count": int(len(positions)),
        "triangle_count": int(len(indices) // 3),
        "vertical_exaggeration": VERTICAL_EXAGGERATION,
        "residual_color_range_m": RESIDUAL_COLOR_RANGE,
        "colormap": COLORMAP_NAME,
        "coordinate_convention": {
            "local_x": "easting - center_x (meters east of grid center)",
            "local_y": "elevation_m * vertical_exaggeration (up)",
            "local_z": "-(northing - center_y) (north = -Z)",
        },
        "center_utm": {"x": center_x, "y": center_y},
        "crs": "EPSG:32718",
        "elevation_range_m": [float(np.nanmin(dem[valid])), float(np.nanmax(dem[valid]))],
        "residual_range_m": [float(np.nanmin(residual[valid])), float(np.nanmax(residual[valid]))],
        "grid_shape": [n_rows, n_cols],
        "cell_size_m": cell_size,
        "positions_dtype": "float32",
        "indices_dtype": "uint32",
        "colors_dtype": "float32",
    }

    with open(OUT_MESH_META, "w") as f:
        json.dump(mesh_meta, f, indent=2)

    print(f"\nWrote positions.bin, indices.bin, colors.bin, mesh_meta.json to {DATA_DIR}")
    print(f"Elevation range (valid cells): {mesh_meta['elevation_range_m']}")
    print(f"Residual range (valid cells): {mesh_meta['residual_range_m']}")
    print(
        "\nNote: this loop-based build is straightforward but not the fastest "
        "at ~5.6M cells. If it's too slow, the row/col loops can be vectorized "
        "with numpy — let me know and I'll rewrite it that way."
    )


if __name__ == "__main__":
    main()
