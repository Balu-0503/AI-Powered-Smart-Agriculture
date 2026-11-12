"""
First local NASA POWER test for the agriculture project.

This script fetches daily point data for a supplied coordinate and saves it
separately from the historical seasonal training dataset.

Example:
python nasa_power_test.py --latitude 16.3067 --longitude 80.4365 --start 20260101 --end 20261031

The coordinates above are an approximate Guntur city point, not a verified
Guntur district polygon centroid. Replace them when using a verified location.
"""
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_FILE = OUTPUT_DIR / "nasa_power_daily.csv"

API_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETERS = "PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,RH2M"


def valid_date(value: str) -> str:
    datetime.strptime(value, "%Y%m%d")
    return value


def main():
    parser = argparse.ArgumentParser(description="Fetch daily NASA POWER climate data.")
    parser.add_argument("--latitude", type=float, required=True)
    parser.add_argument("--longitude", type=float, required=True)
    parser.add_argument("--start", type=valid_date, required=True, help="YYYYMMDD")
    parser.add_argument("--end", type=valid_date, required=True, help="YYYYMMDD")
    parser.add_argument("--location", default="Guntur test point")
    args = parser.parse_args()

    if not -90 <= args.latitude <= 90:
        raise SystemExit("Latitude must be between -90 and 90.")
    if not -180 <= args.longitude <= 180:
        raise SystemExit("Longitude must be between -180 and 180.")
    if args.start > args.end:
        raise SystemExit("Start date must be earlier than or equal to end date.")

    params = {
        "parameters": PARAMETERS,
        "community": "AG",
        "longitude": args.longitude,
        "latitude": args.latitude,
        "start": args.start,
        "end": args.end,
        "format": "JSON",
        "time-standard": "LST",
    }

    print("Requesting NASA POWER daily climate data...")
    response = requests.get(API_URL, params=params, timeout=90)
    response.raise_for_status()
    payload = response.json()

    parameter_data = payload.get("properties", {}).get("parameter", {})
    if not parameter_data:
        raise RuntimeError(
            "NASA POWER response did not contain parameter data. "
            f"Response keys: {list(payload.keys())}"
        )

    first_parameter = next(iter(parameter_data.values()))
    dates = list(first_parameter.keys())
    rows = []

    for date in dates:
        row = {
            "date": datetime.strptime(date, "%Y%m%d").date().isoformat(),
            "location": args.location,
            "latitude": args.latitude,
            "longitude": args.longitude,
            "source": "NASA POWER",
        }
        for parameter, values in parameter_data.items():
            value = values.get(date)
            if value in (-999, -999.0, None):
                value = None
            row[parameter] = value
        rows.append(row)

    result = pd.DataFrame(rows)
    if result.empty:
        raise RuntimeError("NASA POWER returned no daily records for this request.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Upsert by date + coordinate + source; retain earlier downloaded records.
    if OUTPUT_FILE.exists():
        old = pd.read_csv(OUTPUT_FILE)
        combined = pd.concat([old, result], ignore_index=True)
    else:
        combined = result

    combined = combined.drop_duplicates(
        subset=["date", "latitude", "longitude", "source"],
        keep="last",
    ).sort_values(["location", "date"])

    combined.to_csv(OUTPUT_FILE, index=False)

    print(f"\nNASA POWER request successful.")
    print(f"Records returned: {len(result):,}")
    print(f"Date range returned: {result['date'].min()} to {result['date'].max()}")
    print(f"Saved/updated file: {OUTPUT_FILE}")
    print("\nLatest records:")
    print(result.tail(5).to_string(index=False))
    print(
        "\nNote: PRECTOTCORR is daily precipitation (mm/day); "
        "T2M/T2M_MAX/T2M_MIN are temperatures in °C; RH2M is relative humidity (%)."
    )
    print(
        "NASA POWER data are gridded/reanalysis-based estimates, not direct "
        "measurements from a weather station at the exact point."
    )


if __name__ == "__main__":
    main()
