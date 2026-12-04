"""Interactive BESS revenue explorer.  Run:  streamlit run app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from bess.model import Battery, run_year, summarise  # noqa: E402

st.set_page_config(page_title="German BESS Revenue Simulator", layout="wide")
st.title("German BESS Revenue Simulator")
st.caption("Day-ahead arbitrage on DE-LU prices. Each day optimised as a mixed-integer linear program (HiGHS).")

with st.sidebar:
    year = st.selectbox("Year", [2025, 2024, 2023])
    months = st.slider("Months", 1, 12, (1, 12))
    power = st.number_input("Power (MW)", 1.0, 200.0, 10.0)
    duration = st.select_slider("Duration (h)", [1, 2, 3, 4], 2)
    eff = st.slider("Round-trip efficiency", 0.70, 0.95, 0.88)
    cycles = st.slider("Max cycles per day", 0.5, 3.0, 2.0, 0.5)
    deg = st.slider("Degradation cost (EUR per MWh discharged)", 0, 40, 10)
    synthetic = st.checkbox("Use synthetic prices (offline demo)", False)


@st.cache_data(show_spinner="Loading prices ...")
def prices_for(year: int, synthetic: bool) -> pd.Series:
    if synthetic:
        from bess.synthetic import synthetic_prices
        return synthetic_prices(year)
    from bess.data import load_prices
    return load_prices(year)


@st.cache_data(show_spinner="Optimising every day ...")
def simulate(year, months, power, duration, eff, cycles, deg, synthetic, foresight):
    p = prices_for(year, synthetic)
    p = p[(p.index.month >= months[0]) & (p.index.month <= months[1])]
    bat = Battery(power_mw=power, energy_mwh=power * duration, round_trip_eff=eff,
                  max_cycles_per_day=cycles, degradation_eur_per_mwh=deg)
    d = run_year(p, bat, foresight)
    return d, summarise(d, bat)


args = (year, months, power, duration, eff, cycles, deg, synthetic)
perfect, sp = simulate(*args, "perfect")
naive, sn = simulate(*args, "naive")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Net revenue, perfect foresight", f"{sp['net_eur_per_mw_year']/1000:,.1f} k EUR/MW/yr")
c2.metric("Net revenue, naive forecast", f"{sn['net_eur_per_mw_year']/1000:,.1f} k EUR/MW/yr")
c3.metric("Forecast captures", f"{sn['net_revenue_eur']/max(sp['net_revenue_eur'], 1):.0%}")
c4.metric("Cycles per day", f"{sp['cycles_per_day']:.2f}")

st.subheader("Revenue by month (perfect foresight vs naive forecast)")
monthly = pd.DataFrame({
    "Perfect foresight": perfect.revenue_eur.groupby(perfect.index.month).sum(),
    "Naive forecast": naive.revenue_eur.groupby(naive.index.month).sum(),
}) / 1000
st.bar_chart(monthly, y_label="k EUR")

st.subheader("Look at one day")
day = st.date_input("Day", perfect.index[0].date(),
                    min_value=perfect.index[0].date(), max_value=perfect.index[-1].date())
d = perfect.loc[str(day)]
st.line_chart(d[["price_eur_mwh"]], y_label="EUR/MWh")
st.area_chart(d[["soc_mwh"]], y_label="State of charge (MWh)")
