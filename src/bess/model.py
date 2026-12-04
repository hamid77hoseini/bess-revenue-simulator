"""Day-ahead arbitrage optimisation for a battery energy storage system (BESS).

Each delivery day is optimised on its own, the way a day-ahead bid is built:
the battery starts the day at a set state of charge and must end it no lower.
The model is a small mixed-integer linear program solved with HiGHS:

    maximise   sum_t price_t * (d_t - c_t) * dt  -  deg_cost * sum_t d_t * dt
    subject to soc_t = soc_{t-1} + eta_c * c_t * dt - d_t * dt / eta_d
               soc_min <= soc_t <= soc_max,  0 <= c_t <= P * u_t,  0 <= d_t <= P * (1 - u_t)
               sum_t d_t * dt <= cycles_per_day * usable energy
               soc_end >= soc_start

c_t, d_t are charge and discharge power (MW), u_t a binary that blocks charging and
discharging at the same time (it matters when prices are negative).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import pulp


@dataclass
class Battery:
    power_mw: float = 10.0
    energy_mwh: float = 20.0
    round_trip_eff: float = 0.88
    soc_min: float = 0.05          # share of energy_mwh
    soc_max: float = 0.95
    soc_start: float = 0.50
    max_cycles_per_day: float = 2.0
    degradation_eur_per_mwh: float = 10.0  # cost charged on every MWh discharged

    @property
    def usable_mwh(self) -> float:
        return self.energy_mwh * (self.soc_max - self.soc_min)

    @property
    def duration_h(self) -> float:
        return self.energy_mwh / self.power_mw


def _solver():
    try:
        return pulp.HiGHS(msg=False)
    except Exception:  # older PuLP without the highspy interface
        return pulp.PULP_CBC_CMD(msg=False)


def _step_hours(index: pd.DatetimeIndex) -> np.ndarray:
    dt = np.diff(index).astype("timedelta64[s]").astype(float) / 3600  # unit-safe (pandas 2 and 3)
    if len(dt) == 0:
        return np.array([1.0])
    return np.append(dt, dt[-1])


def optimise_day(prices: pd.Series, bat: Battery) -> pd.DataFrame:
    """Optimal schedule for one day of prices (EUR/MWh). Returns one row per time step."""
    n = len(prices)
    dt = _step_hours(prices.index)
    p = prices.to_numpy(dtype=float)
    e = bat.energy_mwh
    eta = np.sqrt(bat.round_trip_eff)

    m = pulp.LpProblem("bess_day", pulp.LpMaximize)
    c = [pulp.LpVariable(f"c{t}", 0, bat.power_mw) for t in range(n)]
    d = [pulp.LpVariable(f"d{t}", 0, bat.power_mw) for t in range(n)]
    u = [pulp.LpVariable(f"u{t}", cat="Binary") for t in range(n)]
    soc = [pulp.LpVariable(f"s{t}", bat.soc_min * e, bat.soc_max * e) for t in range(n)]

    m += pulp.lpSum(p[t] * (d[t] - c[t]) * dt[t] - bat.degradation_eur_per_mwh * d[t] * dt[t] for t in range(n))
    prev = bat.soc_start * e
    for t in range(n):
        m += soc[t] == prev + eta * c[t] * dt[t] - d[t] * dt[t] / eta
        m += c[t] <= bat.power_mw * u[t]
        m += d[t] <= bat.power_mw * (1 - u[t])
        prev = soc[t]
    m += soc[-1] >= bat.soc_start * e
    m += pulp.lpSum(d[t] * dt[t] for t in range(n)) <= bat.max_cycles_per_day * bat.usable_mwh

    status = m.solve(_solver())
    if pulp.LpStatus[status] != "Optimal":
        raise RuntimeError(f"Solver status {pulp.LpStatus[status]} on {prices.index[0].date()}")

    out = pd.DataFrame(index=prices.index)
    out["price_eur_mwh"] = p
    out["charge_mw"] = [v.value() for v in c]
    out["discharge_mw"] = [v.value() for v in d]
    out["soc_mwh"] = [v.value() for v in soc]
    out["dt_h"] = dt
    return out


def settle(schedule: pd.DataFrame, actual: pd.Series, bat: Battery) -> pd.DataFrame:
    """Value a schedule at actual prices (used when the schedule came from a forecast)."""
    s = schedule.copy()
    s["price_eur_mwh"] = actual.reindex(s.index).to_numpy()
    s["revenue_eur"] = s.price_eur_mwh * (s.discharge_mw - s.charge_mw) * s.dt_h
    s["degradation_eur"] = bat.degradation_eur_per_mwh * s.discharge_mw * s.dt_h
    return s


def naive_forecast(prices: pd.Series) -> pd.Series:
    """Persistence forecast: tomorrow looks like today, matched by time of day."""
    prev = prices.copy()
    prev.index = prev.index + pd.Timedelta(days=1)
    tod = lambda ix: ix.hour * 60 + ix.minute
    by_tod = prev.groupby([prev.index.date, tod(prev.index)]).mean()
    keys = list(zip(prices.index.date, tod(prices.index)))
    f = pd.Series([by_tod.get(k, np.nan) for k in keys], index=prices.index)
    return f.ffill().bfill()


def run_year(prices: pd.Series, bat: Battery, foresight: "str | pd.Series" = "perfect") -> pd.DataFrame:
    """Simulate a full period day by day.

    foresight: 'perfect' (plan on actual prices), 'naive' (plan on yesterday's prices),
    or a Series of forecast prices on the same index (e.g. from the ML model).
    The plan is always settled at the actual prices.
    """
    if isinstance(foresight, pd.Series):
        plan_prices = foresight.reindex(prices.index)
    elif foresight == "perfect":
        plan_prices = prices
    else:
        plan_prices = naive_forecast(prices)
    days = []
    for day, actual in prices.groupby(prices.index.date):
        plan = plan_prices.loc[actual.index]
        if plan.isna().any():
            continue
        days.append(settle(optimise_day(plan, bat), actual, bat))
    return pd.concat(days)


def summarise(dispatch: pd.DataFrame, bat: Battery) -> dict:
    disch_mwh = float((dispatch.discharge_mw * dispatch.dt_h).sum())
    gross = float(dispatch.revenue_eur.sum())
    deg = float(dispatch.degradation_eur.sum())
    n_days = dispatch.index.normalize().nunique()
    return {
        **asdict(bat),
        "duration_h": bat.duration_h,
        "days": n_days,
        "gross_revenue_eur": gross,
        "net_revenue_eur": gross - deg,
        "net_eur_per_mw_year": (gross - deg) / bat.power_mw * 365 / max(n_days, 1),
        "full_cycles": disch_mwh / bat.usable_mwh,
        "cycles_per_day": disch_mwh / bat.usable_mwh / max(n_days, 1),
    }
