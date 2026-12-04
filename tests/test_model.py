import numpy as np
import pandas as pd
import pytest

from bess.model import Battery, optimise_day, run_year, settle, summarise


def _day(prices, freq="1h", start="2025-03-10"):
    idx = pd.date_range(start, periods=len(prices), freq=freq, tz="Europe/Berlin")
    return pd.Series(prices, index=idx, dtype=float)


def test_buys_low_sells_high():
    prices = _day([20] * 6 + [150] * 6 + [20] * 6 + [150] * 6)
    bat = Battery(power_mw=10, energy_mwh=20, degradation_eur_per_mwh=0)
    s = optimise_day(prices, bat)
    assert s.loc[prices < 50, "discharge_mw"].sum() == pytest.approx(0, abs=1e-6)
    assert s.loc[prices > 100, "charge_mw"].sum() == pytest.approx(0, abs=1e-6)
    assert settle(s, prices, bat).revenue_eur.sum() > 0


def test_flat_prices_do_nothing():
    s = optimise_day(_day([80] * 24), Battery())
    assert (s.charge_mw + s.discharge_mw).sum() == pytest.approx(0, abs=1e-6)


def test_limits_respected_quarter_hour():
    rng = np.random.default_rng(1)
    prices = _day(rng.normal(80, 60, 96), freq="15min")
    bat = Battery(power_mw=10, energy_mwh=20, max_cycles_per_day=1)
    s = optimise_day(prices, bat)
    assert s.soc_mwh.max() <= bat.soc_max * bat.energy_mwh + 1e-6
    assert s.soc_mwh.min() >= bat.soc_min * bat.energy_mwh - 1e-6
    assert ((s.charge_mw > 1e-6) & (s.discharge_mw > 1e-6)).sum() == 0
    assert (s.discharge_mw * s.dt_h).sum() <= bat.usable_mwh + 1e-6


def test_year_runs_and_perfect_beats_naive():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2025-01-01", "2025-01-14 23:00", freq="1h", tz="Europe/Berlin")
    shape = 60 + 50 * np.sin((idx.hour - 6) / 24 * 2 * np.pi)
    prices = pd.Series(shape + rng.normal(0, 25, len(idx)), index=idx)
    bat = Battery()
    perfect = summarise(run_year(prices, bat, "perfect"), bat)
    naive = summarise(run_year(prices, bat, "naive"), bat)
    assert perfect["net_revenue_eur"] >= naive["net_revenue_eur"]
    assert perfect["cycles_per_day"] <= bat.max_cycles_per_day + 1e-6
    assert perfect["cycles_per_day"] > 0.5  # a real daily spread must be used


def test_step_length_quarter_hour():
    from bess.model import _step_hours
    idx = pd.date_range("2025-10-01", periods=4, freq="15min", tz="Europe/Berlin")
    assert _step_hours(idx) == pytest.approx([0.25] * 4)


def test_forecast_lags_use_only_past_days():
    from bess.forecast import build_features
    idx = pd.date_range("2025-03-01", periods=24 * 10, freq="1h", tz="Europe/Berlin")
    prices = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    fund = pd.DataFrame({"load": 50000.0, "solar": 0.0, "wind": 10000.0, "residual_load": 40000.0}, index=idx)
    f = build_features(prices, fund)
    row = f.loc["2025-03-09 12:00"]
    assert row.price_lag_24h == prices.loc["2025-03-08 12:00"]
    assert row.price_lag_168h == prices.loc["2025-03-02 12:00"]
    assert row.price_d1_max == prices.loc["2025-03-08"].max()
