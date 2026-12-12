"""Download HDB resale flat prices (Jan 2017 onwards) from data.gov.sg.

Usage:
    python src/download_data.py

Saves the raw CSV to data/raw/hdb_resale_2017_onwards.csv.
If the download fails, download the CSV manually from
https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view
and save it to that path.
"""
from pathlib import Path
import time

import pandas as pd
import requests

DATASET_ID = "d_8b84c4ee58e3cfc0ece0d773c8ca6abc"
OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "hdb_resale_2017_onwards.csv"


def download_via_poll() -> bool:
    """Preferred route: ask data.gov.sg for a temporary download link."""
    url = f"https://api-open.data.gov.sg/v1/public/api/datasets/{DATASET_ID}/poll-download"
    for _ in range(5):
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        link = resp.json().get("data", {}).get("url")
        if link:
            csv = requests.get(link, timeout=120)
            csv.raise_for_status()
            OUT_PATH.write_bytes(csv.content)
            return True
        time.sleep(3)
    return False


def download_via_datastore(page_size: int = 10_000) -> None:
    """Fallback route: page through the datastore API."""
    url = "https://data.gov.sg/api/action/datastore_search"
    rows, offset = [], 0
    while True:
        resp = requests.get(
            url,
            params={"resource_id": DATASET_ID, "limit": page_size, "offset": offset},
            timeout=60,
        )
        resp.raise_for_status()
        records = resp.json()["result"]["records"]
        if not records:
            break
        rows.extend(records)
        offset += page_size
        print(f"  fetched {len(rows):,} rows...")
        time.sleep(1)  # be polite to the API
    pd.DataFrame(rows).drop(columns=["_id"], errors="ignore").to_csv(OUT_PATH, index=False)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading HDB resale data from data.gov.sg ...")
    try:
        ok = download_via_poll()
    except Exception as err:  # noqa: BLE001
        print(f"  poll-download failed ({err}); trying datastore API")
        ok = False
    if not ok:
        download_via_datastore()
    df = pd.read_csv(OUT_PATH)
    print(f"Saved {len(df):,} rows to {OUT_PATH}")


if __name__ == "__main__":
    main()
