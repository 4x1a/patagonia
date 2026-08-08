"""
Phase 1 (continued) — Resample DEM onto the kriging grid's 100m raster.

Run from patagonia-viz/scripts/ with patagonia-viz env active:
    conda activate patagonia-viz
    python resample_dem.py

Assumes standard north-up convention for the DEM's target grid (row 0 =
y_max / north, rows increase southward) — this matches real-world compass
orientation and the DEM's own native geotransform.

The kriging residual grid (residual_grid.npy) was pivoted with row 0 =
y_min (south) — likely a pandas pivot_table default ascending sort on y.
Rather than bending the DEM to match that, this script flips the residual
grid to north-up and saves it as residual_grid_northup.npy, so both arrays
end up in correct real-world orientation, not just mutually consistent.
"""

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEM_PATH = DATA_DIR / "spi_full_dem_utm.tif"
GRID_META_PATH = DATA_DIR / "grid_meta.json"
RESIDUAL_GRID_PATH = DATA_DIR / "residual_grid.npy"

OUT_DEM_ARRAY = DATA_DIR / "dem_resampled_100m.npy"
OUT_ALIGNMENT_PNG = DATA_DIR / "alignment_check.png"


def main():
    with open(GRID_META_PATH) as f:
        meta = json.load(f)

    x_min = meta["x_min"]
    y_min = meta["y_min"]
    n_rows = meta["n_rows"]
    n_cols = meta["n_cols"]
    cell_size = meta["cell_size"]

    # North-up target transform: row 0 = y_max (north), rows increase southward.
    # This is the correct real-world orientation and matches how the DEM's own
    # geotransform is already defined. The kriging residual grid, by contrast,
    # was pivoted with row 0 = y_min (south) — likely a pandas pivot_table
    # default ascending sort on y — so THAT array gets flipud'd below instead
    # of bending the DEM to match it.
    y_max = y_min + n_rows * cell_size
    target_transform = from_origin(x_min, y_max, cell_size, cell_size)

    with rasterio.open(DEM_PATH) as src:
        src_crs = src.crs
        src_data = src.read(1)
        src_transform = src.transform

        dest = np.full((n_rows, n_cols), np.nan, dtype=np.float32)

        reproject(
            source=src_data,
            destination=dest,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=target_transform,
            dst_crs=src_crs,  # same CRS, just resampling resolution/offset
            resampling=Resampling.average,  # downsampling fine->coarse: average
            src_nodata=None,
            dst_nodata=np.nan,
        )

    np.save(OUT_DEM_ARRAY, dest)
    print(f"Saved resampled DEM array: {OUT_DEM_ARRAY}  shape={dest.shape}")
    print(f"Elevation range in resampled array: {np.nanmin(dest):.2f} to {np.nanmax(dest):.2f} m")

    # --- Visual alignment check ---
    residual_grid_raw = np.load(RESIDUAL_GRID_PATH)
    print(f"Residual grid shape: {residual_grid_raw.shape} (expect match: {(n_rows, n_cols)})")

    # Flip the residual grid to north-up (row 0 = north) to match the DEM's
    # correct real-world orientation, rather than bending the DEM to match
    # the residual grid's south-up pivot order.
    residual_grid = np.flipud(residual_grid_raw)
    OUT_RESIDUAL_NORTHUP = DATA_DIR / "residual_grid_northup.npy"
    np.save(OUT_RESIDUAL_NORTHUP, residual_grid)
    print(f"Saved north-up residual grid: {OUT_RESIDUAL_NORTHUP}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 8))

    axes[0].imshow(dest, cmap="terrain")
    axes[0].set_title("Resampled DEM (100m, north-up)")
    axes[0].axis("off")

    axes[1].imshow(residual_grid, cmap="RdBu_r", vmin=-50, vmax=50)
    axes[1].set_title("Kriged residual grid (flipped to north-up)")
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig(OUT_ALIGNMENT_PNG, dpi=120)
    print(f"\nSaved side-by-side comparison: {OUT_ALIGNMENT_PNG}")
    print(
        "\n>>> Open alignment_check.png. Both panels should now show true "
        "north-up orientation (compare against a real map of the Southern "
        "Patagonian Icefield — SPI's characteristic north-south trunk shape "
        "should read the same way in both). If they match AND look like a "
        "normal north-up map of the icefield, use residual_grid_northup.npy "
        "(not the original residual_grid.npy) going forward for Phase 2."
    )


if __name__ == "__main__":
    main()
