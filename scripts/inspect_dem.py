"""
Phase 1 — DEM inspection & grid alignment check
Run from patagonia-viz/scripts/ with the patagonia-viz conda env active:

    conda activate patagonia-viz
    python inspect_dem.py

Expects:
    ../data/spi_full_dem_utm.tif
    ../data/grid_meta.json
"""

import json
from pathlib import Path

import rasterio
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEM_PATH = DATA_DIR / "spi_full_dem_utm.tif"
GRID_META_PATH = DATA_DIR / "grid_meta.json"


def inspect_dem():
    if not DEM_PATH.exists():
        raise FileNotFoundError(
            f"DEM not found at {DEM_PATH}. Copy spi_full_dem_utm.tif into data/ first."
        )

    with rasterio.open(DEM_PATH) as src:
        print("=== DEM raw metadata ===")
        print(f"CRS:            {src.crs}")
        print(f"Width x Height: {src.width} x {src.height}")
        print(f"Resolution:     {src.res}")
        print(f"Bounds:         {src.bounds}")
        print(f"Transform:      {src.transform}")
        print(f"Nodata value:   {src.nodata}")
        print(f"Dtype:          {src.dtypes[0]}")

        band = src.read(1, masked=True)
        print("\n=== Elevation stats ===")
        print(f"Min:    {band.min():.2f} m")
        print(f"Max:    {band.max():.2f} m")
        print(f"Mean:   {band.mean():.2f} m")
        print(f"Valid pixel count: {band.count()} / {band.size}")
        print(
            "\nSanity check: real SPI peaks run ~1500-3400m. "
            "If max is far outside that range, suspect a vertical unit issue "
            "(e.g. DEM in feet, or a bad nodata fill)."
        )

        dem_crs = src.crs
        dem_transform = src.transform
        dem_res = src.res

    return dem_crs, dem_transform, dem_res


def compare_to_kriging_grid(dem_crs, dem_transform, dem_res):
    if not GRID_META_PATH.exists():
        raise FileNotFoundError(f"grid_meta.json not found at {GRID_META_PATH}")

    with open(GRID_META_PATH) as f:
        grid_meta = json.load(f)

    print("\n=== Kriging grid_meta.json ===")
    print(grid_meta)

    kriging_cell_size = grid_meta.get("cell_size")
    kriging_x_min = grid_meta.get("x_min")
    kriging_y_min = grid_meta.get("y_min")

    print("\n=== Alignment check ===")
    dem_cell_size = dem_res[0]
    print(f"DEM cell size:      {dem_cell_size}")
    print(f"Kriging cell size:  {kriging_cell_size}")

    if abs(dem_cell_size - kriging_cell_size) > 1e-6:
        print(
            "-> MISMATCH: DEM resolution differs from kriging grid. "
            "Will need resampling (rasterio.warp.reproject) to align."
        )
    else:
        print("-> Cell sizes match.")

    # DEM origin (top-left corner) from its transform
    dem_x_min = dem_transform.c
    dem_y_max = dem_transform.f  # top-left y (north-up raster)
    # kriging grid_meta gives x_min/y_min (likely bottom-left) — compare mod cell_size offsets
    dem_x_mod = dem_x_min % kriging_cell_size
    dem_y_mod = dem_y_max % kriging_cell_size
    kriging_x_mod = kriging_x_min % kriging_cell_size
    kriging_y_mod = kriging_y_min % kriging_cell_size

    print(f"DEM origin (x, y):      ({dem_x_min:.4f}, {dem_y_max:.4f})")
    print(f"DEM origin mod {kriging_cell_size}: ({dem_x_mod:.4f}, {dem_y_mod:.4f})")
    print(f"Kriging origin mod {kriging_cell_size}: ({kriging_x_mod:.4f}, {kriging_y_mod:.4f})")
    print(
        "-> If these mod values don't match, grids are on different sub-cell "
        "offsets and will need resampling/reprojection to share pixel corners, "
        "even if CRS and cell size otherwise agree."
    )

    print(f"\nDEM CRS: {dem_crs}")
    print(
        "-> Confirm this matches the assumed EPSG:32718 (UTM 18S) from the "
        "project notes. If it's something else, that assumption was wrong and "
        "everything downstream (ICESat-2, Cesium anchoring) should use the "
        "DEM's actual CRS instead."
    )


if __name__ == "__main__":
    dem_crs, dem_transform, dem_res = inspect_dem()
    compare_to_kriging_grid(dem_crs, dem_transform, dem_res)
