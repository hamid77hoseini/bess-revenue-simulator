"""Machine-learning forecast of German day-ahead prices.

Only information available before the day-ahead auction (noon on D-1) is used:
- day-ahead forecasts of load, solar and wind (published by the TSOs),
- prices of earlier days (D-1 and D-7 are known by then),
- calendar: hour, weekday, month, German public holidays.

The model is a gradient-boosted tree ensemble (scikit-learn HistGradientBoosting).
It is re-trained every month on all data before that month (walk-forward test),
so no future information leaks into a forecast.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FEATURES = [
    "hour", "dow", "month", "holiday",
    "load", "solar", "wind", "residual_load",
    "rl_day_mean", "rl_day_max", "rl_day_min", "solar_day_sum",
    "price_lag_24h", "price_lag_168h", "price_d1_mean", "price_d1_min", "price_d1_max",
]


def build_features(prices: pd.Series, fund: pd.DataFrame) -> pd.DataFrame:
    """One row per hour. `prices` at any resolution, `fund` hourly."""
    p = prices.resample("1h").mean()
    df = fund.join(p.rename("price"), how="left")
    idx = df.index
    de_holidays = holidays.Germany(years=sorted(set(idx.year)))
    df["hour"], df["dow"], df["month"] = idx.hour, idx.dayofweek, idx.month
    df["holiday"] = [d in de_holidays for d in idx.date]
    day = idx.normalize()
    g = df.groupby(day)
    df["rl_day_mean"] = g.residual_load.transform("mean")
    df["rl_day_max"] = g.residual_load.transform("max")
    df["rl_day_min"] = g.residual_load.transform("min")
    df["solar_day_sum"] = g.solar.transform("sum")
    # Lags by calendar day and hour (robust to daylight-saving days with 23 or 25 hours).
    key = pd.MultiIndex.from_arrays([day, idx.hour])
    by_key = pd.Series(df.price.to_numpy(), index=key).groupby(level=[0, 1]).mean()
    for lag_days, name in ((1, "price_lag_24h"), (7, "price_lag_168h")):
        k = pd.MultiIndex.from_arrays([day - pd.Timedelta(days=lag_days), idx.hour])
        df[name] = by_key.reindex(k).to_numpy()
    daily = df.price.groupby(day).agg(["mean", "min", "max"])
    prev = daily.reindex(day - pd.Timedelta(days=1))
    df["price_d1_mean"], df["price_d1_min"], df["price_d1_max"] = (prev[c].to_numpy() for c in ("mean", "min", "max"))
    return df


def walk_forward(features: pd.DataFrame, test_year: int, seed: int = 0) -> pd.Series:
    """Hourly forecast for test_year, re-training at the start of every month."""
    preds = []
    data = features.dropna(subset=FEATURES + ["price"])
    for month in range(1, 13):
        start = pd.Timestamp(test_year, month, 1, tz=features.index.tz)
        end = start + pd.offsets.MonthBegin()
        train = data[data.index < start]
        test = features[(features.index >= start) & (features.index < end)]
        model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                              l2_regularization=1.0, random_state=seed)
        model.fit(train[FEATURES], train.price)
        preds.append(pd.Series(model.predict(test[FEATURES]), index=test.index))
    return pd.concat(preds).rename("price_forecast")


def to_price_index(hourly_forecast: pd.Series, prices: pd.Series) -> pd.Series:
    """Spread an hourly forecast onto the (hourly or 15-minute) price index."""
    hours = prices.index.tz_convert("UTC").floor("1h").tz_convert(prices.index.tz)  # DST-safe
    return pd.Series(hourly_forecast.reindex(hours).to_numpy(), index=prices.index).ffill().bfill()


def errors(actual: pd.Series, forecast: pd.Series) -> dict:
    e = (forecast - actual).dropna()
    return {"MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e ** 2).mean()))}
