"""Station-level, leakage-safe 24-hour AQI trend dataset and model.

All inputs are OpenAQ hourly sensor observations. The resulting index is an
OpenAQ-derived CPCB-style research estimate, not an official CPCB reading.
"""
from __future__ import annotations

import array
import gzip
import json
import math
import os
import sys
import threading
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HISTORY = ROOT / "data" / "station_hourly_history.jsonl.gz"
MODEL_PATH = ROOT / "models" / "airaware_station_trend.joblib"
REPORT_PATH = ROOT / "reports" / "station_model_validation.json"
POLLUTANTS = ("pm25", "pm10", "no2", "so2", "co", "o3")
LONG_WINDOW = {"pm25", "pm10", "no2", "so2"}
MIN_HOURS = 16
MIN_POLLUTANTS = 3
MIN_HISTORY_DAYS = 30
# Thin-input mode (experimental model only): looser coverage so more stations
# can show an estimate. Always labelled as thin input in the app.
THIN_MIN_HOURS = 8
THIN_MIN_POLLUTANTS = 1

# Continuous CPCB-style breakpoints avoid artificial gaps between integer bands.
BREAKPOINTS = {
    "pm25": ((0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200),
             (90, 120, 200, 300), (120, 250, 300, 400), (250, 500, 400, 500)),
    "pm10": ((0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200),
             (250, 350, 200, 300), (350, 430, 300, 400), (430, 600, 400, 500)),
    "no2": ((0, 40, 0, 50), (40, 80, 50, 100), (80, 180, 100, 200),
            (180, 280, 200, 300), (280, 400, 300, 400), (400, 1000, 400, 500)),
    "so2": ((0, 40, 0, 50), (40, 80, 50, 100), (80, 380, 100, 200),
            (380, 800, 200, 300), (800, 1600, 300, 400), (1600, 2000, 400, 500)),
    "co": ((0, 1, 0, 50), (1, 2, 50, 100), (2, 10, 100, 200),
           (10, 17, 200, 300), (17, 34, 300, 400), (34, 50, 400, 500)),
    "o3": ((0, 50, 0, 50), (50, 100, 50, 100), (100, 168, 100, 200),
           (168, 208, 200, 300), (208, 748, 300, 400), (748, 1000, 400, 500)),
}

FEATURES = (
    "aqi_current", "aqi_lag_24h", "aqi_lag_48h", "aqi_3day_mean",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "pm25", "pm10", "no2", "so2", "co", "o3",
    "pm25_change_24h", "pm10_change_24h", "no2_change_24h",
    "so2_change_24h", "co_change_24h", "o3_change_24h",
)


def _utc(value: Any) -> datetime:
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


# Kept on the interpreter (sys), not in this module's globals: Streamlit can
# re-import app-local modules between reruns, which would silently throw away a
# module-level cache and re-parse the national history on every call (~18 s each).
_HISTORY_INDEX: dict = sys.__dict__.setdefault("_airaware_history_index", {})
_HISTORY_LOCK = sys.__dict__.setdefault("_airaware_history_lock", threading.Lock())


def _history_index(path: Path):
    """Parse the nationwide history once per process into compact columns.

    Reading and JSON-decoding the whole file for every station request is what
    made each station switch take a minute. This keeps ~25 bytes per reading
    (not Python objects) and is rebuilt only if the file changes.
    """
    stat = os.stat(path)
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    with _HISTORY_LOCK:
        cached = _HISTORY_INDEX.get("index")
        if cached and cached[0] == key:
            return cached[1]
        columns = {"s": array.array("q"), "se": array.array("q"), "p": array.array("b"),
                   "t": array.array("d"), "v": array.array("d")}
        pidx = {name: i for i, name in enumerate(POLLUTANTS)}
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    station = int(row["station_id"])
                    sensor = int(row["sensor_id"])
                    pollutant = str(row["pollutant"]).lower()
                    value = float(row["value"])
                    stamp = _utc(row["timestamp"])
                except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Invalid station history at line {line_no}") from exc
                if pollutant not in pidx or not math.isfinite(value) or value < 0:
                    continue
                columns["s"].append(station); columns["se"].append(sensor)
                columns["p"].append(pidx[pollutant]); columns["t"].append(stamp.timestamp())
                columns["v"].append(value)
        arrays = {k: np.frombuffer(v, dtype=v.typecode) if len(v) else np.array([], dtype="d")
                  for k, v in columns.items()}
        order = np.argsort(arrays["s"], kind="stable")
        arrays = {k: v[order] for k, v in arrays.items()}
        _HISTORY_INDEX["index"] = (key, arrays)
        _HISTORY_INDEX["builds"] = _HISTORY_INDEX.get("builds", 0) + 1
        return arrays


def _read_history_cached(path: Path, station_id: int) -> list[dict]:
    arrays = _history_index(path)
    lo = int(np.searchsorted(arrays["s"], station_id, side="left"))
    hi = int(np.searchsorted(arrays["s"], station_id, side="right"))
    rows = []
    for sensor, p, stamp, value in zip(arrays["se"][lo:hi].tolist(), arrays["p"][lo:hi].tolist(),
                                       arrays["t"][lo:hi].tolist(), arrays["v"][lo:hi].tolist()):
        rows.append({"station_id": station_id, "sensor_id": sensor, "pollutant": POLLUTANTS[p],
                     "value": value, "timestamp": datetime.fromtimestamp(stamp, timezone.utc)})
    return rows


def warm_history_cache(path: Path = DEFAULT_HISTORY) -> None:
    """Build the in-process history index ahead of the first station request."""
    path = Path(path)
    if path.exists():
        _history_index(path)


def read_history(path: Path = DEFAULT_HISTORY, *, station_id: int | None = None) -> list[dict]:
    """Read station history, optionally retaining only one station in memory.

    Prediction requests need a single station, while training needs the full
    dataset. Filtering during the streaming read prevents a dashboard request
    from materializing the entire nationwide history in RAM.
    """
    path = Path(path)
    if not path.exists():
        return []
    requested_station = int(station_id) if station_id is not None else None
    if requested_station is not None:
        return _read_history_cached(path, requested_station)
    rows = []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                row_station_id = int(row["station_id"])
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid station history at line {line_no}") from exc
            if requested_station is not None and row_station_id != requested_station:
                continue
            try:
                sensor_id = int(row["sensor_id"])
                pollutant = str(row["pollutant"]).lower()
                value = float(row["value"])
                stamp = _utc(row["timestamp"])
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Invalid station history at line {line_no}") from exc
            if pollutant not in POLLUTANTS or not math.isfinite(value) or value < 0:
                continue
            rows.append({**row, "station_id": row_station_id, "sensor_id": sensor_id,
                         "pollutant": pollutant, "value": value, "timestamp": stamp})
    return rows


def hourly_station_series(records: list[dict]) -> dict[int, dict[str, dict[datetime, float]]]:
    """Latest reading per sensor/hour, then mean co-located sensors per station/hour."""
    sensor_hour: dict[tuple[int, str, datetime, int], tuple[datetime, float]] = {}
    for row in records:
        try:
            station = int(row["station_id"])
            sensor = int(row["sensor_id"])
            pollutant = str(row["pollutant"]).lower()
            stamp = _utc(row["timestamp"])
            value = float(row["value"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if pollutant not in POLLUTANTS or not math.isfinite(value) or value < 0:
            continue
        hour = stamp.replace(minute=0, second=0, microsecond=0)
        key = (station, pollutant, hour, sensor)
        previous = sensor_hour.get(key)
        if previous is None or stamp >= previous[0]:
            sensor_hour[key] = (stamp, value)
    grouped: dict[tuple[int, str, datetime], list[float]] = defaultdict(list)
    for (station, pollutant, hour, _sensor), (_stamp, value) in sensor_hour.items():
        grouped[(station, pollutant, hour)].append(value)
    output: dict[int, dict[str, dict[datetime, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for (station, pollutant, hour), values in grouped.items():
        output[station][pollutant][hour] = float(np.mean(values))
    return output


def _subindex(pollutant: str, concentration: float) -> float | None:
    if not math.isfinite(concentration) or concentration < 0:
        return None
    for low, high, index_low, index_high in BREAKPOINTS[pollutant]:
        if low <= concentration <= high:
            if high == low:
                return float(index_high)
            return index_low + (concentration - low) * (index_high - index_low) / (high - low)
    return 500.0 if concentration > BREAKPOINTS[pollutant][-1][1] else None


def aqi_for_window(series: dict[str, dict[datetime, float]], anchor: datetime, *,
                   min_hours: int = MIN_HOURS,
                   min_pollutants: int = MIN_POLLUTANTS) -> tuple[float | None, dict[str, float]]:
    """AQI from [anchor-24h, anchor), with coverage gates and 8h CO/O3 means."""
    anchor = _utc(anchor).replace(minute=0, second=0, microsecond=0)
    start = anchor - timedelta(hours=24)
    concentrations: dict[str, float] = {}
    subindices: dict[str, float] = {}
    for pollutant in POLLUTANTS:
        values = {hour: value for hour, value in series.get(pollutant, {}).items()
                  if start <= hour < anchor}
        if len(values) < min_hours:
            continue
        if pollutant in LONG_WINDOW:
            concentration = float(np.mean(list(values.values())))
        else:
            ordered = sorted(values.items())
            candidate = None
            for index in range(len(ordered) - 8, -1, -1):
                block = ordered[index:index + 8]
                if len(block) == 8 and all(
                    block[j][0] - block[j - 1][0] == timedelta(hours=1)
                    for j in range(1, 8)
                ):
                    candidate = float(np.mean([item[1] for item in block]))
                    break
            if candidate is None:
                continue
            concentration = candidate
        index = _subindex(pollutant, concentration)
        if index is not None:
            concentrations[pollutant] = concentration
            subindices[pollutant] = index
    if len(subindices) < min_pollutants or not ({"pm25", "pm10"} & subindices.keys()):
        return None, concentrations
    return float(max(subindices.values())), concentrations


def _features_at(series: dict[str, dict[datetime, float]], anchor: datetime, *,
                 min_hours: int = MIN_HOURS,
                 min_pollutants: int = MIN_POLLUTANTS) -> dict | None:
    kw = {"min_hours": min_hours, "min_pollutants": min_pollutants}
    current, concentrations = aqi_for_window(series, anchor, **kw)
    previous, previous_concentrations = aqi_for_window(series, anchor - timedelta(hours=24), **kw)
    previous2, _ = aqi_for_window(series, anchor - timedelta(hours=48), **kw)
    if current is None or previous is None or previous2 is None:
        return None
    hour = anchor.hour + anchor.minute / 60
    weekday = anchor.weekday()
    row = {
        "aqi_current": current,
        "aqi_lag_24h": previous,
        "aqi_lag_48h": previous2,
        "aqi_3day_mean": float(np.mean([current, previous, previous2])),
        "hour_sin": math.sin(2 * math.pi * hour / 24),
        "hour_cos": math.cos(2 * math.pi * hour / 24),
        "weekday_sin": math.sin(2 * math.pi * weekday / 7),
        "weekday_cos": math.cos(2 * math.pi * weekday / 7),
    }
    for pollutant in POLLUTANTS:
        row[pollutant] = concentrations.get(pollutant, np.nan)
        # Concentration trend compares two non-overlapping 24h windows.
        old = previous_concentrations.get(pollutant)
        row[f"{pollutant}_change_24h"] = (
            concentrations[pollutant] - old
            if pollutant in concentrations and old is not None else np.nan
        )
    return row


def build_training_frame(records: list[dict]) -> pd.DataFrame:
    """Create issue-time rows with targets exactly 24h later; no future features."""
    stations = hourly_station_series(records)
    rows = []
    for station_id, pollutants in stations.items():
        all_hours = sorted({hour for values in pollutants.values() for hour in values})
        if not all_hours:
            continue
        first = all_hours[0].replace(minute=0, second=0, microsecond=0)
        last = all_hours[-1].replace(minute=0, second=0, microsecond=0)
        earliest_issue = first + timedelta(hours=72)
        anchor = earliest_issue
        # Train with hourly issue times to cover all inference hours. Validation
        # later samples one fixed hour per station for non-overlapping daily targets.
        while anchor + timedelta(hours=24) <= last + timedelta(hours=1):
            features = _features_at(pollutants, anchor)
            target, _ = aqi_for_window(pollutants, anchor + timedelta(hours=24))
            if features is not None and target is not None:
                rows.append({
                    "station_id": station_id,
                    "issued_at": anchor.isoformat(),
                    **features,
                    "target_aqi_24h": target,
                })
            anchor += timedelta(hours=1)
    if not rows:
        return pd.DataFrame(columns=["station_id", "issued_at", *FEATURES, "target_aqi_24h"])
    return pd.DataFrame(rows).sort_values(["issued_at", "station_id"]).reset_index(drop=True)


def _metrics(frame: pd.DataFrame, predictions: np.ndarray) -> dict:
    actual = frame["target_aqi_24h"].to_numpy(dtype=float)
    persistence = frame["aqi_current"].to_numpy(dtype=float)
    rolling = frame["aqi_3day_mean"].to_numpy(dtype=float)
    model_mae = float(mean_absolute_error(actual, predictions))
    persistence_mae = float(mean_absolute_error(actual, persistence))
    rolling_mae = float(mean_absolute_error(actual, rolling))
    best_baseline = min(persistence_mae, rolling_mae)
    return {
        "samples": int(len(frame)),
        "stations": int(frame["station_id"].nunique()),
        "model_mae": round(model_mae, 3),
        "persistence_mae": round(persistence_mae, 3),
        "three_day_mean_mae": round(rolling_mae, 3),
        "best_baseline_mae": round(best_baseline, 3),
        "improvement_over_best_baseline_pct": round(
            (best_baseline - model_mae) / best_baseline * 100, 3
        ) if best_baseline > 0 else None,
    }


def train_and_validate(records: list[dict], *, model_path: Path = MODEL_PATH,
                       report_path: Path = REPORT_PATH) -> dict:
    """Train only when both chronological and station-held-out tests beat baselines."""
    frame = build_training_frame(records)
    station_timestamps: dict[int, list[datetime]] = defaultdict(list)
    for record in records:
        try:
            station_timestamps[int(record["station_id"])].append(_utc(record["timestamp"]))
        except (KeyError, TypeError, ValueError):
            continue
    mature_stations = {
        station_id for station_id, stamps in station_timestamps.items()
        if stamps and int((max(stamps) - min(stamps)).total_seconds() // 86400) + 1 >= MIN_HISTORY_DAYS
    }
    if not frame.empty:
        frame = frame[frame["station_id"].isin(mature_stations)].reset_index(drop=True)
    stations = sorted(frame["station_id"].unique().tolist()) if not frame.empty else []
    history_days = max(
        (int((max(stamps) - min(stamps)).total_seconds() // 86400) + 1
         for stamps in station_timestamps.values() if stamps),
        default=0,
    )
    if len(frame) < 500 or len(stations) < 50:
        report = {
            "status": "insufficient_data", "samples": int(len(frame)),
            "stations": len(stations), "stations_with_30d_history": len(mature_stations),
            "max_station_history_days": history_days,
            "minimum_samples": 500, "minimum_stations": 50,
            "minimum_history_days_per_station": MIN_HISTORY_DAYS,
            "reason": "Collect more real station-hour history before fitting a station model.",
            "forecast_enabled": False,
        }
        _write_report(report, report_path)
        if Path(model_path).exists():
            Path(model_path).unlink()
        return report

    frame["issued_at"] = pd.to_datetime(frame["issued_at"], utc=True)
    split_time = frame["issued_at"].quantile(0.8)
    # Purge the final 24h of training issue times so no training target window
    # reaches into the chronological test period.
    training_cutoff = split_time - timedelta(hours=24)
    temporal_train = frame[frame["issued_at"] < training_cutoff]
    temporal_test = frame[frame["issued_at"] >= split_time]
    heldout_ids = set(stations[-max(1, int(math.ceil(len(stations) * 0.2))):])
    # The spatial holdout is also future-only: no later dates from training
    # stations are available to the model when predicting held-out stations.
    station_train = frame[
        (~frame["station_id"].isin(heldout_ids))
        & (frame["issued_at"] < training_cutoff)
    ]
    station_test = frame[
        frame["station_id"].isin(heldout_ids)
        & (frame["issued_at"] >= split_time)
    ]

    # For each station, evaluate one fixed UTC issue hour per day. Different
    # stations cover all four 6-hour bands while each station's own test
    # targets remain 24 hours apart and therefore non-overlapping.
    temporal_test_hours = (temporal_test["station_id"].astype(int) % 4) * 6
    station_test_hours = (station_test["station_id"].astype(int) % 4) * 6
    temporal_test_daily = temporal_test[
        temporal_test["issued_at"].dt.hour == temporal_test_hours
    ]
    station_test_daily = station_test[
        station_test["issued_at"].dt.hour == station_test_hours
    ]
    if min(len(temporal_train), len(temporal_test_daily), len(station_train), len(station_test_daily)) < 50:
        report = {
            "status": "insufficient_validation_data", "samples": len(frame),
            "stations": len(stations), "reason": "Not enough non-overlapping daily rows in both holdouts.",
        }
        report["forecast_enabled"] = False
        _write_report(report, report_path)
        if Path(model_path).exists():
            Path(model_path).unlink()
        return report

    def pipeline():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", ExtraTreesRegressor(
                n_estimators=300, min_samples_leaf=3, max_features=0.9,
                random_state=42, n_jobs=-1,
            )),
        ])

    model = pipeline()
    model.fit(temporal_train[list(FEATURES)], temporal_train["target_aqi_24h"])
    temporal_metrics = _metrics(
        temporal_test_daily, model.predict(temporal_test_daily[list(FEATURES)])
    )

    # A second model is fitted without any samples from held-out stations.
    station_model = pipeline()
    station_model.fit(station_train[list(FEATURES)], station_train["target_aqi_24h"])
    station_metrics = _metrics(
        station_test_daily, station_model.predict(station_test_daily[list(FEATURES)])
    )
    temporal_pass = temporal_metrics["model_mae"] < temporal_metrics["best_baseline_mae"] * 0.95
    station_pass = station_metrics["model_mae"] < station_metrics["best_baseline_mae"] * 0.95
    passed = bool(temporal_pass and station_pass)

    report = {
        "schema_version": 1,
        "status": "validated" if passed else "baseline_not_beaten",
        "source": "OpenAQ v3 station hourly sensor history",
        "target": "AQI derived from the following 24-hour station window",
        "forecast_horizon_hours": 24,
        "feature_columns": list(FEATURES),
        "samples": int(len(frame)),
        "stations": len(stations),
        "temporal_split_utc": split_time.isoformat(),
        "temporal_holdout": temporal_metrics,
        "station_holdout_ids": sorted(heldout_ids),
        "station_holdout": station_metrics,
        "minimum_required_improvement_pct": 5.0,
        "temporal_gate_passed": bool(temporal_pass),
        "station_gate_passed": bool(station_pass),
        "forecast_enabled": passed,
        "note": "Research estimate only; not official CPCB AQI or a regulatory 24-hour CPCB average.",
    }
    _write_report(report, report_path)
    model_path = Path(model_path)
    if passed:
        # Refit the approved architecture on all available history only after
        # both untouched evaluation splits have passed their baseline gates.
        final_model = pipeline()
        final_model.fit(frame[list(FEATURES)], frame["target_aqi_24h"])
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": final_model, "features": list(FEATURES),
                     "validation_status": "validated", "report": str(report_path)}, model_path)
    elif model_path.exists():
        model_path.unlink()
    return report


def _write_report(report: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)



def predict_station_forecast(station_id: int, *, issued_at: datetime | None = None,
                             history_path: Path = DEFAULT_HISTORY,
                             model_path: Path = MODEL_PATH,
                             report_path: Path = REPORT_PATH,
                             additional_observations: list[dict] | None = None,
                             max_data_age_hours: float = 6.0) -> dict:
    """Return a forecast only when the approved model and fresh station history exist."""
    report_path = Path(report_path)
    model_path = Path(model_path)
    experimental = False
    exp_model_path = model_path.parent / "airaware_station_experimental.json"
    exp_report_path = report_path.parent / "station_experimental_validation.json"
    validated = False
    if report_path.exists() and model_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            validated = (report.get("status") == "validated"
                         and report.get("forecast_enabled") is True)
        except (OSError, ValueError, json.JSONDecodeError):
            report = {}
    if not validated:
        # Fallback: an explicitly labeled experimental model that beats the
        # baseline on both holdouts but not by the project's 5% bar.
        try:
            exp_report = json.loads(exp_report_path.read_text(encoding="utf-8"))
            experimental = (exp_report.get("status") == "experimental_small_edge"
                            and exp_report.get("forecast_enabled") is True
                            and exp_model_path.exists())
        except (OSError, ValueError, json.JSONDecodeError):
            experimental = False
        if not experimental:
            if not report_path.exists() or not model_path.exists():
                return {"available": False, "reason": "No validated station-level model is published."}
            return {"available": False, "reason": "Station model has not passed both baseline gates."}
    station_id = int(station_id)
    records = read_history(history_path, station_id=station_id)
    # Merge the selected station's current 30-day OpenAQ response in memory.
    # This refreshes the selected station without mixing data across stations
    # or relying on the nationwide background cursor to have run recently.
    for item in additional_observations or []:
        try:
            records.append({
                "station_id": station_id,
                "sensor_id": int(item["sensor_id"]),
                "pollutant": str(item["pollutant"]).lower(),
                "timestamp": item["timestamp"],
                "value": float(item["value"]),
            })
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    series_by_station = hourly_station_series(records)
    series = series_by_station.get(station_id)
    if not series:
        return {"available": False, "reason": "No hourly history is available for this station."}
    anchor = _utc(issued_at or datetime.now(timezone.utc))
    anchor = anchor.replace(minute=0, second=0, microsecond=0)
    features = _features_at(series, anchor)
    thin_input = False
    min_pollutants = MIN_POLLUTANTS
    if features is None and experimental:
        features = _features_at(series, anchor, min_hours=THIN_MIN_HOURS,
                                min_pollutants=THIN_MIN_POLLUTANTS)
        thin_input = features is not None
        min_pollutants = THIN_MIN_POLLUTANTS
    if features is None:
        return {"available": False, "reason": "Station history does not yet meet the 72-hour feature coverage requirement."}
    fresh_pollutants = []
    for pollutant in POLLUTANTS:
        if not math.isfinite(float(features.get(pollutant, np.nan))):
            continue
        recent = sorted(
            hour for hour in series.get(pollutant, {})
            if anchor - timedelta(hours=float(max_data_age_hours)) <= hour < anchor
        )
        if not recent:
            continue
        if pollutant in {"co", "o3"}:
            # The 8-hour sub-index is fresh only if its complete latest window
            # also ends within the freshness limit.
            window_hours = sorted(
                hour for hour in series.get(pollutant, {})
                if anchor - timedelta(hours=14) <= hour < anchor
            )
            fresh_window = any(
                len(window_hours[index:index + 8]) == 8
                and all(window_hours[index + j] - window_hours[index + j - 1]
                        == timedelta(hours=1) for j in range(1, 8))
                and window_hours[index + 7] >= anchor - timedelta(hours=float(max_data_age_hours))
                for index in range(max(0, len(window_hours) - 7))
            )
            if not fresh_window:
                continue
        fresh_pollutants.append(pollutant)
    if len(fresh_pollutants) < min_pollutants or not ({"pm25", "pm10"} & set(fresh_pollutants)):
        return {"available": False, "reason": "Fewer than three eligible pollutants, including PM2.5 or PM10, have fresh station measurements."}
    observed_hours = [
        hour for pollutant in fresh_pollutants
        for hour in series.get(pollutant, {})
        if hour < anchor
    ]
    if not observed_hours:
        return {"available": False, "reason": "No timestamped station measurements are available."}
    age = (anchor - max(observed_hours)).total_seconds() / 3600
    if age < 0 or age > float(max_data_age_hours):
        return {"available": False, "reason": "Station history is stale for a live forecast.", "data_age_hours": round(age, 2)}
    try:
        if experimental:
            from station_experimental import EXP_FEATURES, load_artifact, predict_experimental
            artifact = load_artifact(exp_model_path)
            if (artifact.get("validation_status") != "experimental_small_edge"
                    or artifact.get("features") != list(EXP_FEATURES)):
                return {"available": False, "reason": "Experimental station model failed its schema check."}
            prediction = predict_experimental(artifact, features)
        else:
            artifact = joblib.load(model_path)
            if artifact.get("validation_status") != "validated" or artifact.get("features") != list(FEATURES):
                return {"available": False, "reason": "Station model artifact failed its validation/schema check."}
            prediction = float(artifact["model"].predict(pd.DataFrame([features], columns=FEATURES))[0])
    except Exception as exc:
        return {"available": False, "reason": f"Station model could not produce a forecast: {str(exc)[:160]}"}
    if not math.isfinite(prediction):
        return {"available": False, "reason": "Station model returned a non-finite forecast."}
    return {
        "available": True,
        "station_id": station_id,
        "issued_at": anchor.isoformat().replace("+00:00", "Z"),
        "target_at": (anchor + timedelta(hours=24)).isoformat().replace("+00:00", "Z"),
        "current_aqi": round(float(features["aqi_current"]), 1),
        "predicted_aqi": round(max(0.0, min(500.0, prediction)), 1),
        "data_age_hours": round(age, 2),
        "experimental": bool(experimental),
        "thin_input": bool(thin_input),
        "validation": (
            "Experimental: beats persistence and the 3-day mean on both holdouts, but by less than the 5% bar."
            if experimental else
            "Chronological and held-out-station tests beat persistence and 3-day mean by at least 5%."),
        "basis": "OpenAQ-derived station-hour history; not an official CPCB forecast.",
    }


def calculate_station_aqi_movement(
    station_id: int,
    *,
    issued_at: datetime | None = None,
    history_path: Path = DEFAULT_HISTORY,
    additional_observations: list[dict] | None = None,
    max_data_age_hours: float = 6.0,
) -> dict:
    """Compare consecutive 24-hour AQI windows from the selected station."""
    sid = int(station_id)
    records = read_history(history_path, station_id=sid)
    for item in additional_observations or []:
        try:
            records.append({
                "station_id": sid, "sensor_id": int(item["sensor_id"]),
                "pollutant": str(item["pollutant"]).lower(),
                "timestamp": item["timestamp"], "value": float(item["value"]),
            })
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
    series = hourly_station_series(records).get(sid, {})
    anchor = _utc(issued_at or datetime.now(timezone.utc))
    anchor = anchor.replace(minute=0, second=0, microsecond=0)
    current, _ = aqi_for_window(series, anchor)
    previous, _ = aqi_for_window(series, anchor - timedelta(hours=24))
    if current is None or previous is None:
        return {"available": False, "reason": "Two comparable 24-hour AQI windows are not yet available."}
    recent_hours = [
        hour for pollutant in POLLUTANTS for hour in series.get(pollutant, {})
        if anchor-timedelta(hours=float(max_data_age_hours)) <= hour < anchor
    ]
    if not recent_hours:
        return {"available": False, "reason": "No fresh hourly station observations."}
    age = (anchor-max(recent_hours)).total_seconds()/3600
    if age < 0 or age > float(max_data_age_hours):
        return {"available": False, "reason": "Hourly station observations are stale.", "data_age_hours": round(age, 2)}
    delta = round(float(current)-float(previous), 1)
    direction = "rising" if delta > 5 else "falling" if delta < -5 else "stable"
    return {
        "available": True, "station_id": sid,
        "current_aqi": round(float(current), 1),
        "previous_24h_aqi": round(float(previous), 1),
        "delta": delta, "direction": direction,
        "data_age_hours": round(age, 2),
        "basis": "Difference between consecutive OpenAQ-derived 24-hour station AQI windows.",
    }


def main() -> None:
    records = read_history()
    report = train_and_validate(records)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
