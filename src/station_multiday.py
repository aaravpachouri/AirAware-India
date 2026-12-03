"""Experimental 2-3 day station AQI forecasts from station sensor history.

Same recipe as station_experimental.py (shrunk delta HistGradientBoosting on
station-only features) trained once per horizon, with a purge of horizon+1 days
between training targets and test windows. Each horizon is published only if it
beats the best baseline (persistence or 3-day mean) on BOTH the chronological
holdout and the unseen-station holdout. The anchor the delta is measured from
(persistence or 3-day mean) is chosen from training rows only, never the test
rows. Horizons that fail are not published. Research estimate, not an official
CPCB forecast.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from station_experimental import (EXP_FEATURES, SHRINK, MODEL_KWARGS, _hourly_matrix,
                                  _score, build_frame, export_portable, portable_delta,
                                  experimental_row)
from station_forecast import DEFAULT_HISTORY, THIN_MIN_HOURS, THIN_MIN_POLLUTANTS

ROOT = Path(__file__).resolve().parents[1]
MULTI_MODEL_PATH = ROOT / "models" / "airaware_station_multiday.json"
MULTI_REPORT_PATH = ROOT / "reports" / "station_multiday_validation.json"
HORIZONS = (2, 3)
ANCHORS = ("aqi_current", "aqi_3day_mean")


def predict_multiday(entry: dict, features: dict) -> float:
    row = experimental_row(features)
    row["aqi_3day_mean"] = features["aqi_3day_mean"]
    values = [float(row[name]) for name in EXP_FEATURES]
    delta = portable_delta(entry["model"], values)
    return float(features[entry["anchor"]]) + float(entry.get("shrink", SHRINK)) * delta


def _fit(train: pd.DataFrame, anchor: str):
    model = HistGradientBoostingRegressor(**MODEL_KWARGS)
    model.fit(train[list(EXP_FEATURES)], train["target"] - train[anchor])
    return model


def _pred(model, frame: pd.DataFrame, anchor: str) -> np.ndarray:
    return frame[anchor].to_numpy(float) + SHRINK * model.predict(frame[list(EXP_FEATURES)])


def pick_anchor(train: pd.DataFrame) -> str:
    """Anchor with the lower training-set MAE (no test rows involved)."""
    err = {a: float(np.mean(np.abs(train["target"] - train[a]))) for a in ANCHORS}
    return min(err, key=err.get)


def train_multiday(history_path: Path = DEFAULT_HISTORY, *, model_path: Path = MULTI_MODEL_PATH,
                   report_path: Path = MULTI_REPORT_PATH, horizons=HORIZONS) -> dict:
    matrix = _hourly_matrix(Path(history_path))
    report = {"schema_version": 1, "forecast_horizons_days": list(horizons), "horizons": {},
              "model": "HistGradientBoostingRegressor per horizon (absolute error, depth 2, 300 "
                       "iterations, lr 0.05), delta shrunk 50% toward the chosen anchor",
              "gate": "beats best baseline (persistence, 3-day mean) on both holdouts",
              "note": "Experimental research estimate on only about nine test days of one season. "
                      "Not an official CPCB forecast."}
    models = {}
    for h in horizons:
        frame = build_frame(history_path, h, matrix=matrix, min_hours=THIN_MIN_HOURS,
                            min_pollutants=THIN_MIN_POLLUTANTS)
        if len(frame) < 5000 or frame["station_id"].nunique() < 50:
            report["horizons"][str(h)] = {"status": "insufficient_data", "forecast_enabled": False}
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
        anchor = pick_anchor(t_train)
        t_pred = _pred(_fit(t_train, anchor), t_test, anchor)
        s_pred = _pred(_fit(s_train, anchor), s_test, anchor)
        temporal, station = _score(t_test, t_pred), _score(s_test, s_pred)
        p90 = max(float(np.quantile(np.abs(t_test["target"].to_numpy(float) - t_pred), 0.9)),
                  float(np.quantile(np.abs(s_test["target"].to_numpy(float) - s_pred), 0.9)))
        ti, si = temporal["improvement_over_best_baseline_pct"], station["improvement_over_best_baseline_pct"]
        status = "validated" if ti >= 5 and si >= 5 else (
            "experimental_small_edge" if ti > 0 and si > 0 else "baseline_not_beaten")
        enabled = status != "baseline_not_beaten"
        report["horizons"][str(h)] = {
            "horizon_days": h, "status": status, "forecast_enabled": enabled, "anchor": anchor,
            "temporal_holdout": temporal, "station_holdout": station,
            "purge_hours": 24 * h + 24, "absolute_error_p90": round(p90, 2), "training_rows": int(len(frame))}
        if enabled:
            fitted = _fit(frame, anchor)
            entry = {"model": export_portable(fitted), "anchor": anchor, "shrink": SHRINK,
                     "validation_status": status, "horizon_days": h,
                     "residual_p90": round(p90, 2)}
            probe = frame[list(EXP_FEATURES)].sample(200, random_state=0)
            got = np.array([portable_delta(entry["model"], [float(v) for v in r])
                            for r in probe.to_numpy(float)])
            if not np.allclose(fitted.predict(probe), got, atol=1e-6):
                raise RuntimeError("Portable model export does not match scikit-learn.")
            models[str(h)] = entry
        del frame
    report["validated_or_experimental_horizons"] = [int(k) for k in models]
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if models:
        Path(model_path).write_text(json.dumps({"schema_version": 1, "models": models,
                                                "report": Path(report_path).name}), encoding="utf-8")
    elif Path(model_path).exists():
        Path(model_path).unlink()
    return report


def load_multiday(path: Path | None = None) -> dict:
    try:
        return json.loads(Path(path or MULTI_MODEL_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"models": {}}


if __name__ == "__main__":
    print(json.dumps(train_multiday(), indent=2))
