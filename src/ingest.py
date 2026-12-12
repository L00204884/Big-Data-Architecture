"""
Downloads the raw Red Wine Quality CSV and saves it to data/raw/.

Run:  python src/ingest.py
"""
import io
import json
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path("data/raw")
RAW_FILE = RAW_DIR / "winequality-red.csv"


def download_csv(url):
    """Download a CSV from a URL and return it as a pandas DataFrame."""
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    text = response.content.decode("utf-8-sig")  # 'utf-8-sig' removes a hidden BOM character
    # sep=None lets pandas detect the separator (UCI uses ';', the mirror uses ',')
    return pd.read_csv(io.StringIO(text), sep=None, engine="python")


def main():
    params = json.load(open("params.json"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Try the official UCI source first, then a mirror if UCI is down.
    for url in params["data_urls"]:
        try:
            df = download_csv(url)
            print(f"Downloaded {len(df)} rows from {url}")
            df.to_csv(RAW_FILE, index=False)
            print(f"Saved raw data to {RAW_FILE}")
            return
        except Exception as error:
            print(f"Could not download from {url}: {error}")

    raise SystemExit("All data sources failed - stopping the pipeline.")


if __name__ == "__main__":
    main()
