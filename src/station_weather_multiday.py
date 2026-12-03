"""Weather-aware 1-4 day station AQI forecasts (experimental research estimates).

Same recipe as station_multiday.py (shrunk delta HistGradientBoosting, anchor chosen
on training rows only, purge of horizon+1 days) plus weather *forecast* inputs for
the target day from Open-Meteo's previous-runs archive (what the forecast said `h`
days ahead, with its real error). Each horizon is published only if it beats the best
baseline on BOTH the chronological and unseen-station holdouts; the report also shows
the same split without weather so the weather contribution is visible. Failing horizons
are not published. Not an official CPCB forecast.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import weather_inputs as wi
from station_experimental import (EXP_FEATURES, SHRINK, MODEL_KWARGS, _hourly_matrix, _score,
                                  build_frame, export_portable, portable_delta, experimental_row)
from station_forecast import DEFAULT_HISTORY, THIN_MIN_HOURS, THIN_MIN_POLLUTANTS

ROOT = Path(__file__).resolve().parents[1]
WX_MODEL_PATH = ROOT / "models" / "airaware_station_weather_multiday.json"
WX_REPORT_PATH = ROOT / "reports" / "station_weather_multiday_validation.json"
OM_HISTORY = ROOT / "data" / "open_meteo_station_history.json.gz"
HORIZONS = (1, 2, 3, 4)
FEATURES = tuple(EXP_FEATURES) + tuple(wi.WEATHER_FEATURES)
ANCHORS = ("aqi_current", "aqi_3day_mean")


def predict_weather(entry: dict, features: dict, weather: dict) -> float:
    row = experimental_row(features)
    row["aqi_3day_mean"] = features["aqi_3day_mean"]
    row.update(weather)
    values = []
    for name in entry.get("features", FEATURES):
        v = row.get(name)
        values.append(float("nan") if v is None else float(v))
    return float(features[entry["anchor"]]) + float(entry.get("shrink", SHRINK)) * portable_delta(entry["model"], values)


def station_cells(path: Path = OM_HISTORY) -> dict:
    import gzip
    d = json.load(gzip.open(path, "rt"))
    return {int(k): wi.cell_of(v["lat"], v["lon"]) for k, v in d["stations"].items()}


def add_weather(frame: pd.DataFrame, horizon: int, store: dict, cells: dict) -> pd.DataFrame:
    start = pd.Timestamp(store["start"], tz="UTC")
    blk = (((frame["issued_at"] - start) / pd.Timedelta(hours=wi.BLOCK)).astype(int) - 1).to_numpy()
    out = np.full((len(frame), len(wi.WEATHER_FEATURES)), np.nan, np.float64)
    sid = frame["station_id"].to_numpy()
    tables = {}
    for s in np.unique(sid):
        key = wi.cell_key(cells[s]) if s in cells else None
        if key is None or key not in store["cells"]:
            continue
        if key not in tables:
            tables[key] = wi.weather_table(store["cells"][key], horizon).to_numpy()
        m = sid == s
        b = blk[m]
        t = tables[key]
        ok = (b >= 0) & (b < len(t))
        vals = np.full((m.sum(), t.shape[1]), np.nan)
        vals[ok] = t[b[ok]]
        out[m] = vals
    for j, name in enumerate(wi.WEATHER_FEATURES):
        frame[name] = out[:, j]
    return frame[frame["w_wind"].notna() & frame["w_precip"].notna()].reset_index(drop=True)


def _fit(train, anchor, cols):
    model = HistGradientBoostingRegressor(**MODEL_KWARGS)
    model.fit(train[list(cols)], train["target"] - train[anchor])
    return model


def _pred(model, frame, anchor, cols):
    return frame[anchor].to_numpy(float) + SHRINK * model.predict(frame[list(cols)])


def train_weather_multiday(history_path: Path = DEFAULT_HISTORY, *, model_path: Path = WX_MODEL_PATH,
                           report_path: Path = WX_REPORT_PATH, horizons=HORIZONS,
                           store: dict | None = None) -> dict:
    store = store or wi.load_store()
    cells = station_cells()
    matrix = _hourly_matrix(Path(history_path))
    report = {"schema_version": 1, "horizons": {}, "forecast_horizons_days": list(horizons),
              "weather_source": "Open-Meteo previous-runs archive (forecast issued h days ahead); "
                                "inputs: wind, precipitation, sunlight, cloud, pressure, temperature, humidity",
              "weather_cells": len(store.get("cells", {})),
              "model": "HistGradientBoostingRegressor per horizon (absolute error, depth 2, 300 iterations, "
                       "lr 0.05), delta shrunk 50% toward the chosen anchor",
              "gate": "beats best baseline (persistence, 3-day mean) on both holdouts AND beats the same model "
                      "without weather on both holdouts",
              "note": "Experimental research estimate on only about nine test days of one season. "
                      "Not an official CPCB forecast."}
    models = {}
    for h in horizons:
        frame = build_frame(history_path, h, matrix=matrix, min_hours=THIN_MIN_HOURS,
                            min_pollutants=THIN_MIN_POLLUTANTS)
        frame = add_weather(frame, h, store, cells)
        if len(frame) < 3000 or frame["station_id"].nunique() < 30:
            report["horizons"][str(h)] = {"status": "insufficient_data", "forecast_enabled": False,
                                          "rows": int(len(frame))}
            continue
        split = frame["issued_at"].quantile(0.8)
        cutoff = split - pd.Timedelta(hours=24 * h + 24)
        ids = sorted(frame["station_id"].unique())
        held = set(ids[-int(math.ceil(len(ids) * 0.2)):])

        def daily(d):
            return d[d["issued_at"].dt.hour == (d["station_id"] % 4) * 6]

        t_train = frame[frame["issued_at"] < cutoff]
        t_test = daily(frame[frame["issued_at"] >= split])
        s_train = frame[~frame["station_id"].isin(held) & (frame["issued_at"] < cutoff)]
        s_test = daily(frame[frame["station_id"].isin(held) & (frame["issued_at"] >= split)])
        anchor = min(ANCHORS, key=lambda a: float(np.mean(np.abs(t_train["target"] - t_train[a]))))
        res = {}
        for tag, cols in (("with_weather", FEATURES), ("no_weather", tuple(EXP_FEATURES))):
            t_pred = _pred(_fit(t_train, anchor, cols), t_test, anchor, cols)
            s_pred = _pred(_fit(s_train, anchor, cols), s_test, anchor, cols)
            res[tag] = (_score(t_test, t_pred), _score(s_test, s_pred), t_pred, s_pred)
        temporal, station, t_pred, s_pred = res["with_weather"]
        p90 = max(float(np.quantile(np.abs(t_test["target"].to_numpy(float) - t_pred), 0.9)),
                  float(np.quantile(np.abs(s_test["target"].to_numpy(float) - s_pred), 0.9)))
        ti, si = temporal["improvement_over_best_baseline_pct"], station["improvement_over_best_baseline_pct"]
        status = "validated" if ti >= 5 and si >= 5 else (
            "experimental_small_edge" if ti > 0 and si > 0 else "baseline_not_beaten")
        enabled = status != "baseline_not_beaten"
        # Publish a weather model only if weather actually helps: lower error than the same
        # model without weather on BOTH holdouts. Otherwise the weather-free model stays live.
        no_t, no_s = res["no_weather"][0]["model_mae"], res["no_weather"][1]["model_mae"]
        weather_helps = temporal["model_mae"] < no_t and station["model_mae"] < no_s
        if enabled and not weather_helps:
            enabled, status = False, "no_gain_from_weather"
        report["horizons"][str(h)] = {
            "horizon_days": h, "status": status, "forecast_enabled": enabled, "anchor": anchor,
            "temporal_holdout": temporal, "station_holdout": station,
            "same_split_without_weather": {"temporal": res["no_weather"][0], "station": res["no_weather"][1]},
            "purge_hours": 24 * h + 24, "absolute_error_p90": round(p90, 2), "training_rows": int(len(frame)),
            "test_days": int(t_test["issued_at"].dt.date.nunique())}
        if enabled:
            fitted = _fit(frame, anchor, FEATURES)
            entry = {"model": export_portable(fitted), "anchor": anchor, "shrink": SHRINK,
                     "features": list(FEATURES), "validation_status": status, "horizon_days": h,
                     "residual_p90": round(p90, 2)}
            probe = frame[list(FEATURES)].sample(200, random_state=0)
            got = np.array([portable_delta(entry["model"], [float(v) for v in r]) for r in probe.to_numpy(float)])
            if not np.allclose(fitted.predict(probe), got, atol=1e-6):
                raise RuntimeError("Portable model export does not match scikit-learn.")
            models[str(h)] = entry
        del frame
    report["published_horizons"] = [int(k) for k in models]
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if models:
        Path(model_path).write_text(json.dumps({"schema_version": 1, "models": models,
                                                "report": Path(report_path).name}), encoding="utf-8")
    elif Path(model_path).exists():
        Path(model_path).unlink()
    return report


def load_weather_models(path: Path | None = None) -> dict:
    try:
        return json.loads(Path(path or WX_MODEL_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"models": {}}


if __name__ == "__main__":
    print(json.dumps(train_weather_multiday(), indent=2))
