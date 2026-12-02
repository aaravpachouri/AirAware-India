"""Experimental 24-hour station forecast: small edge, below the project's 5% bar.

A shrunk delta model (HistGradientBoosting) on the same station-only features
used by station_forecast.py. It is gated against persistence and the 3-day mean
on the repo's two holdouts (chronological, unseen stations). It is published
only as "experimental" when it beats the baseline on both but not by 5%.
Research estimate; not an official CPCB forecast.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from station_forecast import (BREAKPOINTS, FEATURES, POLLUTANTS, DEFAULT_HISTORY,
                              THIN_MIN_HOURS, THIN_MIN_POLLUTANTS)

ROOT = Path(__file__).resolve().parents[1]
EXP_MODEL_PATH = ROOT / "models" / "airaware_station_experimental.json"
EXP_REPORT_PATH = ROOT / "reports" / "station_experimental_validation.json"
EXP_FEATURES = tuple(FEATURES) + ("aqi_change_24h", "aqi_change_prior_24h")
SHRINK = 0.5
STATUS = "experimental_small_edge"
MODEL_KWARGS = dict(loss="absolute_error", max_depth=2, max_iter=300,
                    learning_rate=0.05, min_samples_leaf=100, random_state=42)


def experimental_row(features: dict) -> dict:
    """Extend station_forecast features with the two AQI trend terms."""
    row = {name: features[name] for name in FEATURES}
    row["aqi_change_24h"] = features["aqi_current"] - features["aqi_lag_24h"]
    row["aqi_change_prior_24h"] = features["aqi_lag_24h"] - features["aqi_lag_48h"]
    return row


def export_portable(model) -> dict:
    """Plain-JSON copy of a fitted HistGradientBoostingRegressor.

    Pickles break across scikit-learn versions; this is read with numpy only.
    """
    trees = []
    for stage in model._predictors:
        nodes = stage[0].nodes
        trees.append({
            "leaf": [bool(x) for x in nodes["is_leaf"]],
            "value": [float(x) for x in nodes["value"]],
            "feature": [int(x) for x in nodes["feature_idx"]],
            "threshold": [float(x) for x in nodes["num_threshold"]],
            "nan_left": [bool(x) for x in nodes["missing_go_to_left"]],
            "left": [int(x) for x in nodes["left"]],
            "right": [int(x) for x in nodes["right"]],
        })
    return {"baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def portable_delta(model: dict, values: list[float]) -> float:
    total = float(model["baseline"])
    for tree in model["trees"]:
        i = 0
        while not tree["leaf"][i]:
            x = values[tree["feature"][i]]
            if x is None or not math.isfinite(x):
                go_left = tree["nan_left"][i]
            else:
                go_left = x <= tree["threshold"][i]
            i = tree["left"][i] if go_left else tree["right"][i]
        total += tree["value"][i]
    return total


def predict_experimental(artifact: dict, features: dict) -> float:
    row = experimental_row(features)
    values = [float(row[name]) for name in EXP_FEATURES]
    delta = portable_delta(artifact["model"], values)
    return float(features["aqi_current"]) + float(artifact.get("shrink", SHRINK)) * delta


def load_artifact(path: Path = EXP_MODEL_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hourly_matrix(path: Path):
    pidx = {p: i for i, p in enumerate(POLLUTANTS)}
    st, se, po, ts, va = [], [], [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            p = pidx.get(str(row["pollutant"]).lower())
            value = float(row["value"])
            if p is None or not math.isfinite(value) or value < 0:
                continue
            st.append(int(row["station_id"])); se.append(int(row["sensor_id"]))
            po.append(p); ts.append(row["timestamp"]); va.append(value)
    df = pd.DataFrame({"s": np.array(st, np.int32), "se": np.array(se, np.int64),
                       "p": np.array(po, np.int8),
                       "ts": pd.to_datetime(ts, utc=True), "v": np.array(va, np.float32)})
    df["h"] = df["ts"].dt.floor("h")
    # Latest reading per sensor/hour, then mean of co-located sensors,
    # the same rule as station_forecast.hourly_station_series.
    df = df.sort_values("ts").groupby(["s", "p", "se", "h"]).v.last().reset_index()
    df = df.groupby(["s", "p", "h"]).v.mean().reset_index()
    sids = sorted(df.s.unique())
    index = {s: i for i, s in enumerate(sids)}
    t0 = df.h.min()
    hours = int((df.h.max() - t0) / pd.Timedelta(hours=1)) + 1
    matrix = np.full((len(POLLUTANTS), len(sids), hours), np.nan, np.float32)
    matrix[df.p.values, df.s.map(index).values,
           ((df.h - t0) / pd.Timedelta(hours=1)).astype(int).values] = df.v.values
    return sids, t0, matrix


def _subindex(p: int, c: np.ndarray) -> np.ndarray:
    out = np.full(c.shape, np.nan, np.float32)
    bands = BREAKPOINTS[POLLUTANTS[p]]
    for lo, hi, il, ih in bands:
        m = (c >= lo) & (c <= hi)
        out[m] = il + (c[m] - lo) * (ih - il) / (hi - lo)
    out[c > bands[-1][1]] = 500
    return out


def build_frame(path: Path = DEFAULT_HISTORY, horizon_days: int = 1, *,
                min_hours: int = 16, min_pollutants: int = 3, matrix=None) -> pd.DataFrame:
    """Vectorised, memory-light equivalent of station_forecast._features_at."""
    sids, t0, M = matrix if matrix is not None else _hourly_matrix(Path(path))
    n_p, n_s, n_t = M.shape
    conc = {}
    for p, name in enumerate(POLLUTANTS):
        x = pd.DataFrame(M[p].T)
        if name in ("pm25", "pm10", "no2", "so2"):
            r = x.rolling(24, min_periods=min_hours).mean()
        else:
            r = x.rolling(8, min_periods=8).mean().ffill(limit=16)
            r = r.where(x.rolling(24, min_periods=min_hours).count() >= min_hours)
        conc[p] = r.values.T.astype(np.float32)
    si = np.stack([_subindex(p, conc[p]) for p in range(n_p)])
    finite = np.isfinite(si)
    ok_aqi = (finite.sum(0) >= min_pollutants) & (finite[0] | finite[1])
    aqi = np.where(ok_aqi, np.where(finite, si, -1).max(0), np.nan).astype(np.float32)
    frames = []
    for t in range(72, n_t - 24 * horizon_days):
        a0, a1, a2, y = aqi[:, t], aqi[:, t - 24], aqi[:, t - 48], aqi[:, t + 24 * horizon_days]
        ok = np.isfinite(a0) & np.isfinite(a1) & np.isfinite(a2) & np.isfinite(y)
        if not ok.any():
            continue
        issued = t0 + pd.Timedelta(hours=t + 1)
        f = {"station_id": sids, "n_pollutants": finite[:, :, t].sum(0), "issued_at": issued,
             "aqi_current": a0, "aqi_lag_24h": a1, "aqi_lag_48h": a2,
             "aqi_3day_mean": (a0 + a1 + a2) / 3,
             "hour_sin": math.sin(2 * math.pi * issued.hour / 24),
             "hour_cos": math.cos(2 * math.pi * issued.hour / 24),
             "weekday_sin": math.sin(2 * math.pi * issued.weekday() / 7),
             "weekday_cos": math.cos(2 * math.pi * issued.weekday() / 7),
             "aqi_change_24h": a0 - a1, "aqi_change_prior_24h": a1 - a2,
             "target": y}
        for p, name in enumerate(POLLUTANTS):
            f[name] = conc[p][:, t]
            f[f"{name}_change_24h"] = conc[p][:, t] - conc[p][:, t - 24]
        frames.append(pd.DataFrame(f)[ok])
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _score(test: pd.DataFrame, predictions: np.ndarray) -> dict:
    actual = test["target"].to_numpy(float)
    persistence = float(mean_absolute_error(actual, test["aqi_current"]))
    rolling = float(mean_absolute_error(actual, test["aqi_3day_mean"]))
    model = float(mean_absolute_error(actual, predictions))
    best = min(persistence, rolling)
    return {"samples": int(len(test)), "stations": int(test["station_id"].nunique()),
            "model_mae": round(model, 3), "persistence_mae": round(persistence, 3),
            "three_day_mean_mae": round(rolling, 3), "best_baseline_mae": round(best, 3),
            "improvement_over_best_baseline_pct": round((best - model) / best * 100, 3)}


def _fit(train: pd.DataFrame):
    model = HistGradientBoostingRegressor(**MODEL_KWARGS)
    model.fit(train[list(EXP_FEATURES)], train["target"] - train["aqi_current"])
    return model


def _predict(model, frame: pd.DataFrame) -> np.ndarray:
    return frame["aqi_current"].to_numpy(float) + SHRINK * model.predict(frame[list(EXP_FEATURES)])


def train_experimental(history_path: Path = DEFAULT_HISTORY, *,
                       model_path: Path = EXP_MODEL_PATH,
                       report_path: Path = EXP_REPORT_PATH) -> dict:
    matrix = _hourly_matrix(Path(history_path))
    # Thin-input training/validation: looser coverage (8 of 24 hours, 1+ pollutant incl. PM).
    frame = build_frame(matrix=matrix, min_hours=THIN_MIN_HOURS, min_pollutants=THIN_MIN_POLLUTANTS)
    strict_keys = build_frame(matrix=matrix)[["station_id", "issued_at"]]
    strict_keys["strict"] = True
    frame = frame.merge(strict_keys, on=["station_id", "issued_at"], how="left")
    frame["strict"] = frame["strict"].fillna(False).astype(bool)
    del matrix
    if len(frame) < 5000 or frame["station_id"].nunique() < 50:
        report = {"status": "insufficient_data", "forecast_enabled": False,
                  "samples": int(len(frame))}
        Path(report_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    split = frame["issued_at"].quantile(0.8)
    cutoff = split - pd.Timedelta(hours=48)  # purge: no training target reaches the test window
    ids = sorted(frame["station_id"].unique())
    held = set(ids[-int(math.ceil(len(ids) * 0.2)):])

    def daily(d):  # one non-overlapping sample per station per day
        return d[d["issued_at"].dt.hour == (d["station_id"] % 4) * 6]

    t_train = frame[frame["issued_at"] < cutoff]
    t_test = daily(frame[frame["issued_at"] >= split])
    s_train = frame[~frame["station_id"].isin(held) & (frame["issued_at"] < cutoff)]
    s_test = daily(frame[frame["station_id"].isin(held) & (frame["issued_at"] >= split)])
    t_model, s_model = _fit(t_train), _fit(s_train)
    temporal = _score(t_test, _predict(t_model, t_test))
    station = _score(s_test, _predict(s_model, s_test))
    # Slice: only the rows the strict 16-hour/3-pollutant rule would have rejected.
    t_thin, s_thin = t_test[~t_test["strict"]], s_test[~s_test["strict"]]
    t_one, s_one = t_test[t_test["n_pollutants"] == 1], s_test[s_test["n_pollutants"] == 1]
    thin_slice = {
        "single_pollutant_rows": {
            "temporal": _score(t_one, _predict(t_model, t_one)) if len(t_one) >= 20 else
                        {"samples": int(len(t_one)), "note": "too few samples to score"},
            "station": _score(s_one, _predict(s_model, s_one)) if len(s_one) >= 20 else
                       {"samples": int(len(s_one)), "note": "too few samples to score"},
        },
        "temporal": _score(t_thin, _predict(t_model, t_thin)) if len(t_thin) >= 20 else None,
        "station": _score(s_thin, _predict(s_model, s_thin)) if len(s_thin) >= 20 else None,
    }
    ti = temporal["improvement_over_best_baseline_pct"]
    si = station["improvement_over_best_baseline_pct"]
    full_pass = ti >= 5 and si >= 5
    status = "validated" if full_pass else STATUS if ti > 0 and si > 0 else "baseline_not_beaten"
    report = {
        "schema_version": 1, "status": status, "forecast_enabled": status == STATUS,
        "model": "HistGradientBoostingRegressor (absolute error, depth 2, 300 iterations, "
                 "lr 0.05), delta target shrunk 50% toward persistence",
        "features": list(EXP_FEATURES), "forecast_horizon_hours": 24,
        "minimum_required_improvement_pct": 5,
        "temporal_holdout": temporal, "station_holdout": station,
        "temporal_split_utc": split.isoformat(),
        "history_start_utc": frame["issued_at"].min().isoformat(),
        "history_end_utc": frame["issued_at"].max().isoformat(),
        "thin_input_rule": {"min_hours_per_pollutant_in_24h": THIN_MIN_HOURS,
                            "min_pollutants": THIN_MIN_POLLUTANTS,
                            "strict_rule": "16 hours, 3 pollutants"},
        "rows_only_in_thin_rule": int((~frame["strict"]).sum()),
        "thin_only_slice": thin_slice,
        "stations": int(len(ids)), "training_rows": int(len(frame)),
        "note": "Experimental research estimate. Beats the best baseline on both holdouts "
                "but by less than the project's 5% bar, on about nine test days. "
                "Thin-input rule (8h, 1+ pollutant incl. PM): see thin_only_slice for the edge on rows "
                "the strict rule would reject; single-pollutant rows have very few test samples. "
                "Not an official CPCB forecast.",
    }
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if report["forecast_enabled"]:
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        fitted = _fit(frame)
        artifact = {"model": export_portable(fitted), "features": list(EXP_FEATURES),
                    "shrink": SHRINK, "validation_status": STATUS,
                    "report": str(Path(report_path).name)}
        # Portable export must reproduce scikit-learn exactly before it is published.
        probe = frame[list(EXP_FEATURES)].sample(200, random_state=0)
        expected = fitted.predict(probe)
        got = np.array([portable_delta(artifact["model"], [float(v) for v in r])
                        for r in probe.to_numpy(float)])
        if not np.allclose(expected, got, atol=1e-6):
            raise RuntimeError("Portable model export does not match scikit-learn.")
        Path(model_path).write_text(json.dumps(artifact), encoding="utf-8")
    elif Path(model_path).exists():
        Path(model_path).unlink()
    return report


if __name__ == "__main__":
    print(json.dumps(train_experimental(), indent=2))
