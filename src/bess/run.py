"""Run the BESS study from the command line.

    python -m bess.run --years 2024 2025                # real prices (downloads once)
    python -m bess.run --years 2025 --synthetic         # offline test with made-up prices
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .model import Battery, run_year, summarise

RESULTS = Path(__file__).resolve().parents[2] / "results"


def get_prices(year: int, synthetic: bool) -> pd.Series:
    if synthetic:
        from .synthetic import synthetic_prices
        return synthetic_prices(year)
    from .data import load_prices
    return load_prices(year)


def ml_forecast(year: int, prices: pd.Series) -> pd.Series:
    """Walk-forward ML price forecast for `year`, trained on the year before and earlier months."""
    from .data import load_prices
    from .forecast import build_features, errors, to_price_index, walk_forward
    from .fundamentals import load_fundamentals
    from .model import naive_forecast
    hist = pd.concat([load_prices(year - 1), prices])
    fund = pd.concat([load_fundamentals(year - 1), load_fundamentals(year)])
    fc = to_price_index(walk_forward(build_features(hist, fund), year), prices)
    e_ml, e_nv = errors(prices, fc), errors(prices, naive_forecast(prices))
    print(f"{year} forecast MAE: ML {e_ml['MAE']:.1f} vs naive {e_nv['MAE']:.1f} EUR/MWh")
    return fc


def study(prices: pd.Series, year: int, base: Battery, ml: pd.Series | None = None
          ) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    rows, dispatches = [], {}
    plans = {"perfect": "perfect", "naive": "naive"}
    if ml is not None:
        plans["ml"] = ml
    for duration in (1, 2, 4):
        bat = replace(base, energy_mwh=base.power_mw * duration)
        for foresight, plan in plans.items():
            print(f"{year}: {duration} h battery, {foresight} foresight ...", flush=True)
            disp = run_year(prices, bat, plan)
            rows.append({"year": year, "foresight": foresight, **summarise(disp, bat)})
            dispatches[f"{duration}h_{foresight}"] = disp
    return pd.DataFrame(rows), dispatches


def plots(summary: pd.DataFrame, dispatches: dict[str, pd.DataFrame], year: int) -> None:
    s = summary[summary.year == year]
    piv = s.pivot(index="duration_h", columns="foresight", values="net_eur_per_mw_year") / 1000
    piv.index = [f"{d:g} h" for d in piv.index]
    order = [c for c in ("perfect", "ml", "naive") if c in piv.columns]
    labels = {"perfect": "Perfect foresight (upper bound)", "ml": "ML forecast", "naive": "Naive forecast (yesterday)"}
    colors = {"perfect": "#1f4e79", "ml": "#2a9d8f", "naive": "#c0c0c0"}
    ax = piv[order].plot.bar(rot=0, figsize=(8, 4.2), color=[colors[c] for c in order], width=0.8)
    ax.set(xlabel="Battery duration", ylabel="Net revenue (k EUR per MW per year)",
           title=f"Day-ahead arbitrage, DE-LU {year}")
    ax.legend([labels[c] for c in order], frameon=False)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.0f", fontsize=8, padding=2)
    plt.tight_layout(); plt.savefig(RESULTS / f"revenue_by_duration_{year}.png", dpi=150); plt.close()

    d = dispatches["2h_perfect"]
    monthly = d.revenue_eur.groupby(d.index.month).sum() / 1000
    ax = monthly.plot.bar(rot=0, figsize=(8, 4), color="#3b7dd8")
    ax.set_xticks(range(len(monthly)), ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"][: len(monthly)])
    ax.set(xlabel="", ylabel="Gross revenue (k EUR)", title=f"2 h / 10 MW battery by month, {year}")
    plt.tight_layout(); plt.savefig(RESULTS / f"monthly_revenue_{year}.png", dpi=150); plt.close()

    daily = d.revenue_eur.groupby(d.index.date).sum()
    best = pd.Timestamp(daily.idxmax())
    day = d.loc[str(best.date())]
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.step(day.index, day.price_eur_mwh, where="post", color="black", label="Price")
    ax1.set_ylabel("Price (EUR/MWh)")
    ax2 = ax1.twinx()
    soc_end = day.index + pd.to_timedelta(day.dt_h, unit="h")  # soc_mwh is the value at the END of each step
    ax2.plot(soc_end, day.soc_mwh, color="#2a9d8f", lw=2, label="State of charge")
    ax2.fill_between(soc_end, day.soc_mwh, alpha=0.2, color="#2a9d8f")
    ax2.set_ylabel("State of charge (MWh)")
    import matplotlib.dates as mdates
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=day.index.tz))
    ax1.set_title(f"Best day of {year}: {best.date()}, {daily.max():,.0f} EUR")
    fig.tight_layout(); fig.savefig(RESULTS / f"best_day_{year}.png", dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="+", default=[2024, 2025])
    ap.add_argument("--power", type=float, default=10.0)
    ap.add_argument("--cycles", type=float, default=2.0)
    ap.add_argument("--degradation", type=float, default=10.0)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--no-ml", action="store_true", help="skip the machine-learning forecast")
    a = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    base = Battery(power_mw=a.power, max_cycles_per_day=a.cycles, degradation_eur_per_mwh=a.degradation)
    tables = []
    for year in a.years:
        prices = get_prices(year, a.synthetic)
        ml = None if (a.synthetic or a.no_ml) else ml_forecast(year, prices)
        summary, disp = study(prices, year, base, ml)
        tables.append(summary)
        plots(summary, disp, year)
    out = pd.concat(tables)
    out.to_csv(RESULTS / "summary.csv", index=False)
    cols = ["year", "duration_h", "foresight", "net_eur_per_mw_year", "net_revenue_eur", "cycles_per_day"]
    out[cols].round(2).to_excel(RESULTS / "summary.xlsx", index=False)
    print(out[cols].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
