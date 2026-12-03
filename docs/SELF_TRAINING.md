# Self-training loop

AirAware retrains itself. Nobody has to run anything: data flows in daily, models retrain, gates decide what ships, and the app reads whatever is currently published.

## The daily loop

```
OpenAQ sensors ──► Prospective station validation (01:17 and 13:17 UTC)
                     │  appends station-hour history + logs forecasts for later scoring
                     ▼
              Self-training loop  (runs after every ingest, plus 04:37 / 10:11 / 16:49 / 22:26 UTC)
                1. modelled_inputs    free Open-Meteo / CAMS history -> retrain the modelled-input fallback
                2. live_ledger        log fresh live forecasts, score matured ones against later sensor readings
                3. station_multiday   retrain the 2-3 day station models
                4. weather_inputs     top up the weather-forecast cache (paced, append-only)
                5. weather_multiday   retrain weather-aware 1-4 day models once the cache is complete
                6. ingestion_health   flag stale sensor ingestion
                     ▼
        reports/loop_status.json  ·  reports/loop_badge.json  ·  scoreboard (reports/forecast_accuracy.json)
                     ▼
              Streamlit app reads published models and reports
```

Other scheduled jobs keep running on their own: the station trend model and the adaptive monthly model (both retrain from the same ingested history) and the AQI evaluation tests on every change.

## Gates

A model reaches the app only if it beats the best baseline (persistence and 3-day mean) on **both** the chronological holdout and the unseen-station holdout. A weather-aware model must also beat the same model without weather on both holdouts, otherwise the weather-free model stays live. Passing by under 5% is published as experimental, not validated.

If a horizon that was published stops passing a retrain, the previous model stays live for **7 days** and is marked as retained in the status file, then it is retired. Nothing relaxes a gate and nothing claims validation the reports do not show.

## Rate limits and caching

Open-Meteo's free tier is the tightest limit. The weather cache is append-only: after the first backfill each run fetches only the new days. Each run has a request budget (`WEATHER_CELL_DAY_BUDGET`, default 6000 cell-days), pauses between calls, and stops cleanly if the API answers with a rate limit, keeping partial progress for the next trigger. The weather model trains only when at least 95% of grid cells are complete. The cache lives in the GitHub Actions cache (it is not committed) and rebuilds itself if evicted.

## Visibility

- `reports/loop_status.json`: per-step status, gate numbers, last healthy run, retained models.
- `reports/loop_badge.json`: powers the README badge.
- Any failed step opens (or refreshes) a GitHub issue labelled `self-training-loop`, and closes it when a run is healthy again.
- A separate watchdog workflow checks twice a day that the loop and sensor ingestion are fresh. If not, it opens an issue and triggers a run.
- The dashboard shows the date of the last healthy loop run under the 30-day outlook.

## Honest limits

Only about two months of station history exist, so day 3+ cannot pass the gates yet. The loop keeps testing it. Once more history (a second season) accumulates, a validated day 3 can appear on its own without code changes.
