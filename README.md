# German BESS Revenue Simulator

> **Status: work in progress.** Day-ahead model done; intraday and balancing markets come next.

**Question:** How much could a 10 MW grid-scale battery have earned from day-ahead arbitrage in Germany (DE-LU) in 2024 and 2025, and how does that change with battery duration, cycling limits and degradation cost?

## Key findings (day-ahead only, net of 10 EUR/MWh degradation cost)

Net revenue in k EUR per MW of power per year. "Perfect" knows all prices in advance (upper bound). "ML" plans on the machine-learning price forecast, "naive" on yesterday's prices. Every plan is settled at the real prices.

| Duration | 2024 perfect | 2024 ML | 2024 naive | 2025 perfect | 2025 ML | 2025 naive |
|---|---|---|---|---|---|---|
| 1 h | 31.4 | 28.0 | 24.2 | 38.1 | 33.1 | 29.6 |
| 2 h | 57.8 | 52.9 | 44.2 | 68.9 | 62.0 | 54.4 |
| 4 h | 91.2 | 84.6 | 69.5 | 110.0 | 101.8 | 88.0 |

1. **2025 paid about 19% more than 2024** for a 2 h battery (68.9 vs 57.8 k EUR/MW), driven by wider daily spreads from more solar.
2. **A better price forecast is worth real money.** The ML forecast cuts the price error from 26.1 to 18.3 EUR/MWh (MAE, 2025) and lifts a 2 h battery from 79% to 90% of the theoretical maximum: about 7,600 EUR more per MW per year.
3. **Longer batteries earn more per MW but less per MWh installed:** in 2025, 38.1 k EUR per MWh for 1 h, 34.4 for 2 h and 27.5 for 4 h. Because storage capacity (MWh) drives most of the investment cost, the extra hours have diminishing returns.
4. **Revenue is seasonal:** spring to early autumn earns 2 to 3 times more per month than December (see chart).

![Revenue by duration](results/revenue_by_duration_2025.png)
![Monthly revenue](results/monthly_revenue_2025.png)
![Best day](results/best_day_2025.png)

## Data
- Day-ahead prices DE-LU from the [Energy-Charts API](https://api.energy-charts.info/) (Fraunhofer ISE), with [SMARD](https://www.smard.de/) (Bundesnetzagentur) as fallback. The code handles both hourly and 15-minute prices.
- Day-ahead forecasts of load, solar and wind for Germany, also from Energy-Charts. These are published before the auction, so the ML model only uses information a trader really has.

## Method
- Each delivery day is a mixed-integer linear program (PuLP + HiGHS): maximise arbitrage revenue minus a degradation cost per MWh discharged, subject to power, energy, state-of-charge window, round-trip efficiency, a daily cycle limit and "no charging and discharging at the same time".
- **Perfect foresight** gives the upper bound. **Naive forecast** plans on yesterday's prices and settles at the real ones.
- **ML forecast:** gradient-boosted trees (scikit-learn) on load, solar and wind forecasts, residual load, price lags (D-1, D-7) and calendar features incl. German holidays. Walk-forward test: the model is re-trained each month on data before that month only, so there is no look-ahead.
- Sensitivity: duration 1/2/4 h, cycle limit, degradation cost.

## Limitations
- Day-ahead only. Intraday trading and balancing markets (FCR, aFRR), which make up much of real BESS revenue in Germany, are not modelled yet (planned).
- The ML model forecasts hourly prices; since October 2025 the market has 15-minute prices, so intra-hour shape is not forecast.
- No grid fees, taxes or imbalance costs. Linear efficiency, no temperature or ageing model.

## Run it
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
cd src && python -m bess.run --years 2024 2025       # downloads prices once, writes results/
cd .. && streamlit run app.py                         # interactive dashboard
pytest                                                # tests
```

## Kurzfassung (Deutsch)
Simulation der Erlöse eines 10-MW-Batteriespeichers aus Day-Ahead-Arbitrage im deutschen Strommarkt 2024-2025, mit Optimierung pro Tag (MILP, HiGHS) und Sensitivitätsanalyse zu Speicherdauer, Zyklenzahl und Degradationskosten.

## Author
Seyed Hamid Seyed Hosseini, M.Eng. Smart Building Technologies (SRH Berlin).
