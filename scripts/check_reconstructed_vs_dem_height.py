"""
Directly compare positions.bin (DEM height) vs positions_reconstructed.bin
(DEM + residual height) at the vertex level, undoing vertical exaggeration,
to check whether the height difference matches the known residual
statistics (median ~-4.37m) or whether something in the build step is
introducing an unexpected systematic offset.

Run from patagonia-viz/scripts/ with patagonia-viz env active:
    conda activate patagonia-viz
    python check_reconstructed_vs_dem_height.py
"""

import json
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
POSITIONS_DEM_PATH = DATA_DIR / "positions.bin"
POSITIONS_RECON_PATH = DATA_DIR / "positions_reconstructed.bin"
MESH_META_PATH = DATA_DIR / "mesh_meta.json"


def main():
    with open(MESH_META_PATH) as f:
        mesh_meta = json.load(f)
    exaggeration = mesh_meta["vertical_exaggeration"]
    print(f"Vertical exaggeration: {exaggeration}x")

    dem_positions = np.fromfile(POSITIONS_DEM_PATH, dtype=np.float32).reshape(-1, 3)
    recon_positions = np.fromfile(POSITIONS_RECON_PATH, dtype=np.float32).reshape(-1, 3)

    print(f"DEM mesh vertex count: {len(dem_positions):,}")
    print(f"Reconstructed mesh vertex count: {len(recon_positions):,}")

    if len(dem_positions) != len(recon_positions):
        print("\n*** MISMATCH: vertex counts differ! These should be identical "
              "if build_terrain_mesh.py and build_surface_layers.py used the "
              "same mask. This alone could explain visual weirdness — the two "
              "meshes may not correspond vertex-for-vertex. ***")
        return

    # y is the exaggerated height in local coordinates; undo exaggeration to
    # get back to real meters
    dem_height_m = dem_positions[:, 1] / exaggeration
    recon_height_m = recon_positions[:, 1] / exaggeration

    diff_m = recon_height_m - dem_height_m

    print(f"\nHeight difference (reconstructed - DEM), in real meters, undoing exaggeration:")
    print(f"  mean:   {np.mean(diff_m):.3f} m")
    print(f"  median: {np.median(diff_m):.3f} m")
    print(f"  std:    {np.std(diff_m):.3f} m")
    print(f"  min:    {np.min(diff_m):.3f} m")
    print(f"  max:    {np.max(diff_m):.3f} m")

    print(
        "\nExpected from Phase 2's residual check: median ~-4.37m, 75th pct ~+0.10m."
        "\nIf the numbers above roughly match that: the DATA is correct, and the "
        "'sits higher' impression is a RENDERING/visual issue (likely the seam "
        "at the context-terrain boundary, or a few clipped-but-still-large "
        "outlier spikes drawing the eye) — not a bug in this build step."
        "\nIf the numbers above are dramatically different (e.g. tens of meters "
        "positive on average): something in build_surface_layers.py is "
        "introducing a real, unexpected offset — worth re-checking the script "
        "logic directly rather than assuming it's just visual."
    )

    # Check exaggeration comparison too — verify DEM heights alone match
    # between this file and what build_terrain_mesh.py should have produced.
    # (No independent reference here, but at least sanity-check they're
    # plausible: real SPI elevations run ~0-3600m.)
    print(f"\nDEM height (real meters) range in this mesh: {dem_height_m.min():.1f} to {dem_height_m.max():.1f}")
    print(f"Reconstructed height (real meters) range in this mesh: {recon_height_m.min():.1f} to {recon_height_m.max():.1f}")


if __name__ == "__main__":
    main()
