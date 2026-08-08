"""
Inspect candidate ICESat-2 parquet files + kriging parquet metadata to help
decide (a) what temporal window "2022" means in the kriging pipeline vs.
the ICESat-2 pipeline, and (b) which of the four candidate files is the
right one to reuse for Phase 3.

Run from patagonia-viz/scripts/ with patagonia-viz env active:
    conda activate patagonia-viz
    python inspect_icesat2_candidates.py

EDIT ICESAT_DIR below to point at wherever your four candidate files
actually live (likely wherever the Colab pipeline output landed locally,
not necessarily inside patagonia-viz/data/).
"""

import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KRIGING_PATH = DATA_DIR / "merged_kriging_results.parquet"

# <-- EDIT THIS to the actual folder containing your 4 candidate files
ICESAT_DIR = Path.home() / "Desktop" / "patagonia-viz" / "data" / "atl06_data_2022"

CANDIDATES = [
    "points_on_ice_2022.parquet",
    "points_2022_precap.parquet",
    "binned_clean_2022.parquet",
    "rgi_binned_clean_2022.parquet",
]


def inspect_kriging_metadata():
    print("=" * 70)
    print("KRIGING FILE METADATA")
    print("=" * 70)
    pf = pq.ParquetFile(KRIGING_PATH)
    schema = pf.schema_arrow
    print(f"Columns: {schema.names}")

    kv_meta = schema.metadata
    if kv_meta:
        print("\nEmbedded key-value metadata:")
        for k, v in kv_meta.items():
            key = k.decode() if isinstance(k, bytes) else k
            val = v.decode() if isinstance(v, bytes) else v
            # pandas metadata blobs are long JSON; truncate for readability
            if len(val) > 500:
                val = val[:500] + "... [truncated]"
            print(f"  {key}: {val}")
    else:
        print("\nNo embedded key-value metadata found.")

    # Check for any date/time-like column directly
    date_like = [c for c in schema.names if any(
        kw in c.lower() for kw in ["date", "time", "year", "epoch", "acq"]
    )]
    print(f"\nDate/time-like columns found: {date_like if date_like else 'NONE'}")


def inspect_candidate(path: Path):
    print("\n" + "=" * 70)
    print(f"CANDIDATE: {path.name}")
    print("=" * 70)
    if not path.exists():
        print(f"  NOT FOUND at {path} — update ICESAT_DIR or check filename/location.")
        return

    pf = pq.ParquetFile(path)
    print(f"Row count: {pf.metadata.num_rows:,}")
    schema = pf.schema_arrow
    print(f"Columns ({len(schema.names)}): {schema.names}")

    # Pull a sample to inspect actual values (avoid loading huge files fully)
    df_sample = pd.read_parquet(path).head(500000) if pf.metadata.num_rows < 2_000_000 else None
    if df_sample is None:
        # for very large files, just read a few columns fully for stats
        df_sample = pd.read_parquet(path, columns=schema.names[:min(8, len(schema.names))])

    date_like_cols = [c for c in schema.names if any(
        kw in c.lower() for kw in ["date", "time", "year", "epoch", "acq"]
    )]
    if date_like_cols:
        for col in date_like_cols:
            try:
                print(f"  {col}: min={df_sample[col].min()}  max={df_sample[col].max()}")
            except Exception as e:
                print(f"  {col}: could not summarize ({e})")
    else:
        print("  No obvious date/time column found by name.")

    # Spatial extent, if x/y or lon/lat present
    for xcol, ycol in [("x", "y"), ("easting", "northing"), ("longitude", "latitude"), ("lon", "lat")]:
        if xcol in df_sample.columns and ycol in df_sample.columns:
            print(f"  Spatial extent ({xcol}/{ycol}): "
                  f"x=[{df_sample[xcol].min():.2f}, {df_sample[xcol].max():.2f}]  "
                  f"y=[{df_sample[ycol].min():.2f}, {df_sample[ycol].max():.2f}]")
            break

    # Quick peek at first few rows for anything informative
    print("\n  First 3 rows:")
    print(df_sample.head(3).to_string())


if __name__ == "__main__":
    inspect_kriging_metadata()
    for fname in CANDIDATES:
        inspect_candidate(ICESAT_DIR / fname)
