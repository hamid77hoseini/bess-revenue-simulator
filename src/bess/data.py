"""Download German day-ahead electricity prices (bidding zone DE-LU).

Primary source: Energy-Charts API (Fraunhofer ISE), free, no key.
Fallback: SMARD (Bundesnetzagentur), free, no key.
Prices are cached as CSV in data/raw/ so each year is downloaded only once.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TIMEOUT = 60


def _energy_charts(start: str, end: str) -> pd.Series:
    url = "https://api.energy-charts.info/price"
    r = requests.get(url, params={"bzn": "DE-LU", "start": start, "end": end}, timeout=TIMEOUT)
    r.raise_for_status()
    js = r.json()
    idx = pd.to_datetime(js["unix_seconds"], unit="s", utc=True)
    return pd.Series(js["price"], index=idx, name="price_eur_mwh", dtype="float64")


def _smard(start: str, end: str, resolution: str = "hour") -> pd.Series:
    """SMARD filter 4169 = day-ahead price DE/LU. resolution: 'hour' or 'quarterhour'."""
    base = "https://www.smard.de/app/chart_data/4169/DE"
    stamps = requests.get(f"{base}/index_{resolution}.json", timeout=TIMEOUT).json()["timestamps"]
    t0 = pd.Timestamp(start, tz="Europe/Berlin").value // 10**6
    t1 = (pd.Timestamp(end, tz="Europe/Berlin") + pd.Timedelta(days=1)).value // 10**6
    week = 7 * 24 * 3600 * 1000
    parts = []
    for ts in stamps:
        if ts + week < t0 or ts > t1:
            continue
        rows = requests.get(f"{base}/4169_DE_{resolution}_{ts}.json", timeout=TIMEOUT).json()["series"]
        parts.extend(r for r in rows if r[1] is not None)
    s = pd.Series({pd.to_datetime(t, unit="ms", utc=True): v for t, v in parts}, name="price_eur_mwh")
    return s.sort_index().loc[pd.Timestamp(t0, unit="ms", tz="UTC"):pd.Timestamp(t1, unit="ms", tz="UTC")]


def load_prices(year: int, refresh: bool = False) -> pd.Series:
    """Return day-ahead prices for one calendar year, indexed in Europe/Berlin time."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / f"day_ahead_DE-LU_{year}.csv"
    if cache.exists() and not refresh:
        s = pd.read_csv(cache, index_col=0, parse_dates=True)["price_eur_mwh"]
    else:
        start, end = f"{year}-01-01", f"{year}-12-31"
        try:
            s = _energy_charts(start, end)
        except Exception as exc:  # network or API change: fall back to SMARD
            print(f"Energy-Charts failed ({exc}); trying SMARD")
            s = _smard(start, end)
        s = s[~s.index.duplicated()].sort_index()
        s.to_csv(cache, header=True)
    s.index = pd.to_datetime(s.index, utc=True).tz_convert("Europe/Berlin")
    return s.loc[str(year)]
