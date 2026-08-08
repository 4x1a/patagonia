"""
Diagnostic: check whether dem_resampled_100m.npy (built fresh this session
from spi_full_dem_utm.tif) shares the same vertical datum/reference as the
dem_h values used when the ORIGINAL kriged_residual was computed (visible
in points_2022_precap.parquet's own dem_h column).

If there's a large, consistent offset between the two, that's a datum
mismatch (e.g. WGS84 ellipsoidal vs EGM2008 geoid) — not real elevation
change — and explains a uniform "reconstructed surface sits higher" effect
that wouldn't show up in the residual's own statistics.

Run from patagonia-viz/scripts/ with patagonia-viz env active:
    conda activate patagonia-viz
    python check_dem_datum_offset.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRECAP_PATH = DATA_DIR / "atl06_data_2022" / "points_2022_precap.parquet"
DEM_PATH = DATA_DIR / "dem_resampled_100m.npy"
GRID_META_PATH = DATA_DIR / "grid_meta.json"


def main():
    with open(GRID_META_PATH) as f:
        grid_meta = json.load(f)
    x_min, y_min = grid_meta["x_min"], grid_meta["y_min"]
    n_rows, n_cols, cell_size = grid_meta["n_rows"], grid_meta["n_cols"], grid_meta["cell_size"]
    y_max = y_min + n_rows * cell_size

    dem = np.load(DEM_PATH)

    df = pd.read_parquet(PRECAP_PATH, columns=["x_m", "y_m", "dem_h", "h_li", "h_li_egm2008", "residual", "residual_corrected"])
    print(f"Loaded {len(df):,} points from points_2022_precap.parquet")

    easting = df["x_m"].to_numpy()
    northing = df["y_m"].to_numpy()

    col = np.round((easting - x_min) / cell_size).astype(int)
    row = np.round((y_max - northing) / cell_size).astype(int)
    in_bounds = (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols)
    print(f"Points outside dem_resampled_100m.npy bounds: {(~in_bounds).sum():,} (dropped)")

    session_dem_h = np.full(len(df), np.nan)
    session_dem_h[in_bounds] = dem[row[in_bounds], col[in_bounds]]

    valid = in_bounds & ~np.isnan(session_dem_h)
    original_dem_h = df["dem_h"].to_numpy()[valid]
    session_dem_h = session_dem_h[valid]

    offset = original_dem_h - session_dem_h

    print(f"\nComparing original dem_h (from precap parquet) vs this session's dem_resampled_100m.npy")
    print(f"Valid comparison points: {valid.sum():,}")
    print(f"Offset (original - session) stats:")
    print(f"  mean:   {np.mean(offset):.3f} m")
    print(f"  median: {np.median(offset):.3f} m")
    print(f"  std:    {np.std(offset):.3f} m")
    print(f"  min:    {np.min(offset):.3f} m")
    print(f"  max:    {np.max(offset):.3f} m")

    print(
        "\nInterpretation:"
        "\n  - If mean/median offset is close to 0 with small std (a few meters,"
        "\n    consistent with resampling/interpolation noise): the two DEM"
        "\n    references agree, and the 'reconstructed sits higher' issue is"
        "\n    NOT a datum mismatch — look elsewhere (rendering, exaggeration,"
        "\n    or a genuine signal)."
        "\n  - If mean/median offset is a large, consistent, non-zero value"
        "\n    (tens of meters) with LOW std: strong evidence of a systematic"
        "\n    datum offset (e.g. geoid vs ellipsoid) between the DEM used at"
        "\n    kriging time and dem_resampled_100m.npy used in this session."
        "\n  - If offset has HIGH std with no consistent central value: likely"
        "\n    not a simple datum shift, more likely a spatial/registration"
        "\n    issue or genuine spatially-varying signal."
    )

    # Also check h_li vs h_li_egm2008 — tells us whether this dataset's own
    # ellipsoidal-to-geoid correction (done in the original Colab pipeline)
    # was itself substantial, for context.
    h_li = df["h_li"].to_numpy()[valid]
    h_li_egm = df["h_li_egm2008"].to_numpy()[valid]
    egm_correction = h_li_egm - h_li
    print(f"\nFor reference — h_li_egm2008 - h_li (the ellipsoidal->geoid correction already applied in this dataset):")
    print(f"  mean: {np.mean(egm_correction):.3f} m, std: {np.std(egm_correction):.3f} m")


if __name__ == "__main__":
    main()
