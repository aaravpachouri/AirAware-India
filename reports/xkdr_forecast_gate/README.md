# 12-month XKDR forecast gate test (Oct 2025 - Sep 2026)

Research result only. Nothing is enabled and no model or app behaviour changes.

Data: XKDR India Air Quality Database (CPCB CAAQM), reconstructed station-hour AQI built by
`scripts/build_xkdr_cpcb_aqi.py` from the 12 monthly partitions (571 stations with enough history).
Source: XKDR Forum, CC BY 4.0. Values are republished as received, and the AQI is a CPCB-methodology
reconstruction, not official CPCB AQI. Station ids are XKDR ids and are not matched to OpenAQ ids.

Config fixed before the test set was looked at: HistGradientBoosting (absolute error, depth 2,
300 iterations, lr 0.05), target = change from today's AQI, shrunk 50% toward persistence, features =
own-station history and sub-indices, calendar, 2-degree regional and national mean AQI with trends,
station deviation from region, lat/lon. Gate = repo gate: 80% time split with purge, last-20% station-id
holdout, one non-overlapping sample per station per day, model must beat the best of persistence and
3-day mean by 5% on both holdouts. Issue times every 6 hours.

| Horizon | Temporal gain | Unseen-station gain | Result |
|---|---|---|---|
| 1 day | +2.2% | +2.0% | fail |
| 2 days | +3.6% | +3.3% | fail |
| 3 days | +2.1% | +2.0% | fail |

The temporal test window is Jul 9 to Sep 28, 2026 (monsoon). The exploratory walk-forward in
`scripts/xkdr_forecast_walkforward.py` (2-day horizon, train on everything before each month) shows
the model loses to the baseline in Dec and Jan (-1.4%, -3.0%, only one winter in training) and gains
0.7% to 5.2% from Feb to Sep. It never clears 5% consistently. The walk-forward is exploratory and is
not a gate.
