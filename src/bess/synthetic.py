"""Synthetic German-like prices, only for tests and for trying the code offline."""
import numpy as np
import pandas as pd


def synthetic_prices(year: int = 2025, freq: str = "15min", seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:45", freq=freq, tz="Europe/Berlin")
    h = idx.hour + idx.minute / 60
    doy = idx.dayofyear.to_numpy()
    solar = np.clip(np.sin((h - 6) / 14 * np.pi), 0, None) * (0.5 + 0.5 * np.sin((doy - 80) / 365 * 2 * np.pi))
    evening = np.exp(-((h - 19) ** 2) / 4)
    morning = np.exp(-((h - 8) ** 2) / 3)
    base = 85 + 45 * evening + 25 * morning - 90 * solar
    noise = rng.normal(0, 18, len(idx))
    return pd.Series(base + noise, index=idx, name="price_eur_mwh")
