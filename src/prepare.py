"""Clean the raw HDB data and engineer features.

Usage:
    python src/prepare.py

Reads  data/raw/hdb_resale_2017_onwards.csv
Writes data/processed/hdb_clean.csv
"""
from pathlib import Path
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "hdb_resale_2017_onwards.csv"
OUT_PATH = ROOT / "data" / "processed" / "hdb_clean.csv"

# Rough grouping of HDB towns into regions (based on URA planning regions)
REGION = {
    "ANG MO KIO": "North-East", "BEDOK": "East", "BISHAN": "Central",
    "BUKIT BATOK": "West", "BUKIT MERAH": "Central", "BUKIT PANJANG": "West",
    "BUKIT TIMAH": "Central", "CENTRAL AREA": "Central", "CHOA CHU KANG": "West",
    "CLEMENTI": "West", "GEYLANG": "Central", "HOUGANG": "North-East",
    "JURONG EAST": "West", "JURONG WEST": "West", "KALLANG/WHAMPOA": "Central",
    "MARINE PARADE": "Central", "PASIR RIS": "East", "PUNGGOL": "North-East",
    "QUEENSTOWN": "Central", "SEMBAWANG": "North", "SENGKANG": "North-East",
    "SERANGOON": "North-East", "TAMPINES": "East", "TOA PAYOH": "Central",
    "WOODLANDS": "North", "YISHUN": "North",
}


def parse_remaining_lease(value) -> float:
    """Convert '61 years 04 months' (or a plain number) to years as a float."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    years = re.search(r"(\d+)\s*year", str(value))
    months = re.search(r"(\d+)\s*month", str(value))
    y = int(years.group(1)) if years else 0
    m = int(months.group(1)) if months else 0
    return y + m / 12


def storey_mid(value: str) -> float:
    """'10 TO 12' -> 11.0"""
    low, high = str(value).split(" TO ")
    return (int(low) + int(high)) / 2


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month"] = pd.to_datetime(df["month"], format="%Y-%m")
    df["year"] = df["month"].dt.year
    df["remaining_lease_years"] = df["remaining_lease"].apply(parse_remaining_lease)
    df["storey_mid"] = df["storey_range"].apply(storey_mid)
    df["flat_age"] = df["year"] - df["lease_commence_date"]
    df["price_per_sqm"] = df["resale_price"] / df["floor_area_sqm"]
    df["region"] = df["town"].map(REGION).fillna("Other")
    df["flat_model"] = df["flat_model"].str.title()

    # Basic sanity filters
    df = df.drop_duplicates()
    df = df[(df["floor_area_sqm"] > 20) & (df["resale_price"] > 50_000)]
    df = df.dropna(subset=["remaining_lease_years"])
    return df.reset_index(drop=True)


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    print(f"Raw rows: {len(raw):,}")
    df = clean(raw)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Clean rows: {len(df):,} -> {OUT_PATH}")


if __name__ == "__main__":
    main()
