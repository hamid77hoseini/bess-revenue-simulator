"""Day-ahead forecasts of load, solar and wind for Germany (Energy-Charts API).

These forecasts are published before the day-ahead auction closes, so they are
information a trader really has when bidding. Cached in data/raw/.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from .data import RAW_DIR, TIMEOUT

TYPES = ["load", "solar", "wind_onshore", "wind_offshore"]


def _fetch(ptype: str, start: str, end: str, retries: int = 6) -> pd.Series:
    for attempt in range(retries):
        r = requests.get(
            "https://api.energy-charts.info/public_power_forecast",
            params={"country": "de", "production_type": ptype, "forecast_type": "day-ahead",
                    "start": start, "end": end},
            timeout=TIMEOUT,
        )
        if r.status_code != 429:  # 429 = rate limited: wait and try again
            break
        time.sleep(10 * (attempt + 1))
    r.raise_for_status()
    time.sleep(1)  # be polite to a free API
    js = r.json()
    idx = pd.to_datetime(js["unix_seconds"], unit="s", utc=True)
    return pd.Series(js["forecast_values"], index=idx, name=ptype, dtype="float64")


def load_fundamentals(year: int, refresh: bool = False) -> pd.DataFrame:
    """Hourly mean day-ahead forecasts (MW) for one year, Europe/Berlin time."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"fundamentals_DE_{year}.csv"
    if cache.exists() and not refresh:
        df = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        cols = {}
        for t in TYPES:
            parts = [_fetch(t, f"{year}-{m:02d}-01", (pd.Timestamp(year, m, 1) + pd.offsets.MonthEnd()).strftime("%Y-%m-%d"))
                     for m in range(1, 13)]
            s = pd.concat(parts)
            cols[t] = s[~s.index.duplicated()]
        df = pd.DataFrame(cols).sort_index()
        df.to_csv(cache)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("Europe/Berlin")
    df = df.resample("1h").mean()
    df["wind"] = df.wind_onshore + df.wind_offshore
    df["residual_load"] = df.load - df.solar - df.wind
    return df
