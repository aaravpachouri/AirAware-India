"""Modelled-input 24-hour AQI forecast for stations without usable hourly sensor feeds.

Input: Open-Meteo's free, keyless air-quality API (CAMS atmospheric-composition
model analysis, roughly 11 km grid) sampled at the station's latitude/longitude.
Target: the station's own OpenAQ-derived sensor AQI 24 hours later. The model is
trained on the ~480 stations that do have sensor history, so its output is
calibrated against real sensor readings. It is a research estimate, labelled
"experimental" in the app; it is not an official CPCB forecast.
"""
from __future__ import annotations

import gzip
import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from station_forecast import BREAKPOINTS, POLLUTANTS, DEFAULT_HISTORY

ROOT = Path(__file__).resolve().parents[1]
OM_HISTORY_PATH = ROOT / "data" / "open_meteo_station_history.json.gz"
MOD_MODEL_PATH = ROOT / "models" / "airaware_station_modelled.json"
MOD_REPORT_PATH = ROOT / "reports" / "station_modelled_validation.json"
OM_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
OM_KEYS = {"pm25": "pm2_5", "pm10": "pm10", "no2": "nitrogen_dioxide",
           "so2": "sulphur_dioxide", "co": "carbon_monoxide", "o3": "ozone"}
OM_HOURLY = ",".join(OM_KEYS[p] for p in POLLUTANTS)
MOD_FEATURES = (
    "aqi_current", "aqi_lag_24h", "aqi_lag_48h", "aqi_3day_mean",
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos",
    "pm25", "pm10", "no2", "so2", "co", "o3",
    "pm25_change_24h", "pm10_change_24h", "no2_change_24h",
    "so2_change_24h", "co_change_24h", "o3_change_24h",
    "aqi_change_24h", "aqi_change_prior_24h", "lat", "lon",
)
STATUS = "experimental_modelled_input"
MODEL_KWARGS = dict(loss="squared_error", max_depth=3, max_iter=300,
                    learning_rate=0.05, min_samples_leaf=200, random_state=42)


def om_to_matrix(hourly: dict) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Open-Meteo hourly dict -> (times, matrix[pollutant, 1, hour]) in AirAware units."""
    times = pd.to_datetime(hourly["time"], utc=True)
    m = np.full((len(POLLUTANTS), 1, len(times)), np.nan, np.float32)
    for p, name in enumerate(POLLUTANTS):
        vals = hourly.get(OM_KEYS[name]) or []
        v = np.array([np.nan if x is None else float(x) for x in vals], np.float32)
        if name == "co":
            v = v / 1000.0  # ug/m3 -> mg/m3 (CPCB breakpoint unit)
        m[p, 0, :len(v)] = v[:len(times)]
    return times, m


def _subindex(p: int, c: np.ndarray) -> np.ndarray:
    out = np.full(c.shape, np.nan, np.float32)
    bands = BREAKPOINTS[POLLUTANTS[p]]
    for lo, hi, il, ih in bands:
        m = (c >= lo) & (c <= hi)
        out[m] = il + (c[m] - lo) * (ih - il) / (hi - lo)
    out[c > bands[-1][1]] = 500
    return out


def station_arrays(M: np.ndarray, min_hours: int = 16, min_pollutants: int = 3):
    """Rolling concentrations, sub-indices and AQI for a [pollutant, station, hour] matrix."""
    conc = {}
    for p, name in enumerate(POLLUTANTS):
        x = pd.DataFrame(M[p].T)
        if name in ("pm25", "pm10", "no2", "so2"):
            r = x.rolling(24, min_periods=min_hours).mean()
        else:
            r = x.rolling(8, min_periods=8).mean().ffill(limit=16)
            r = r.where(x.rolling(24, min_periods=min_hours).count() >= min_hours)
        conc[p] = r.values.T.astype(np.float32)
    si = np.stack([_subindex(p, conc[p]) for p in range(len(POLLUTANTS))])
    finite = np.isfinite(si)
    ok = (finite.sum(0) >= min_pollutants) & (finite[0] | finite[1])
    aqi = np.where(ok, np.where(finite, si, -1).max(0), np.nan).astype(np.float32)
    return conc, aqi


def features_at(M: np.ndarray, t: int, issued: pd.Timestamp, lat: float, lon: float,
                station: int = 0):
    """Feature dict for column t of station `station`, or None when inputs are incomplete."""
    conc, aqi = station_arrays(M)
    if t < 48:
        return None
    a0, a1, a2 = (float(aqi[station, t - k]) for k in (0, 24, 48))
    if not all(math.isfinite(x) for x in (a0, a1, a2)):
        return None
    f = {"aqi_current": a0, "aqi_lag_24h": a1, "aqi_lag_48h": a2,
         "aqi_3day_mean": (a0 + a1 + a2) / 3,
         "hour_sin": math.sin(2 * math.pi * issued.hour / 24),
         "hour_cos": math.cos(2 * math.pi * issued.hour / 24),
         "weekday_sin": math.sin(2 * math.pi * issued.weekday() / 7),
         "weekday_cos": math.cos(2 * math.pi * issued.weekday() / 7),
         "aqi_change_24h": a0 - a1, "aqi_change_prior_24h": a1 - a2,
         "lat": float(lat), "lon": float(lon)}
    for p, name in enumerate(POLLUTANTS):
        f[name] = float(conc[p][station, t])
        f[f"{name}_change_24h"] = float(conc[p][station, t] - conc[p][station, t - 24])
    return f


def region_confidence(lat: float, lon: float, report: dict) -> dict:
    """Confidence for a location from the nearest region's within-region test (not a guarantee)."""
    regions = report.get("within_region") or []
    if not regions:
        return {"level": "unknown", "note": "No regional test is available."}
    near = min(regions, key=lambda r: (r["mean_lat"] - lat) ** 2 + (r["mean_lon"] - lon) ** 2)
    level = near.get("confidence", "unknown")
    note = (f"Nearest tested region ({near['mean_lat']:.1f}N, {near['mean_lon']:.1f}E, {near['stations']} stations): "
            f"{near['improvement_pct']:+.1f}% vs the best baseline on held-out stations")
    return {"level": level, "note": note, "region_improvement_pct": near["improvement_pct"]}


def portable_predict(artifact: dict, features: dict) -> float:
    from station_experimental import portable_delta
    values = [float(features[n]) for n in artifact["features"]]
    return float(portable_delta(artifact["model"], values))


def load_artifact(path: Path = MOD_MODEL_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fetch_open_meteo(lat: float, lon: float, *, past_days: int = 6, session=None) -> dict:
    import requests
    getter = session.get if session is not None else requests.get
    resp = getter(OM_URL, params={"latitude": round(float(lat), 3), "longitude": round(float(lon), 3),
                                  "hourly": OM_HOURLY, "past_days": past_days,
                                  "forecast_days": 1, "timezone": "UTC"}, timeout=25)
    resp.raise_for_status()
    return resp.json()["hourly"]


def predict_modelled_forecast(lat: float, lon: float, *, issued_at: datetime | None = None,
                              hourly: dict | None = None, model_path: Path = MOD_MODEL_PATH,
                              report_path: Path = MOD_REPORT_PATH) -> dict:
    """Tomorrow's AQI for any lat/lon from free modelled air-quality inputs."""
    try:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        if not (report.get("forecast_enabled") is True and Path(model_path).exists()):
            return {"available": False, "reason": "Modelled-input model is not published."}
        artifact = load_artifact(model_path)
    except (OSError, ValueError):
        return {"available": False, "reason": "Modelled-input model is not published."}
    if lat is None or lon is None or not (math.isfinite(float(lat)) and math.isfinite(float(lon))):
        return {"available": False, "reason": "Station coordinates are unavailable."}
    try:
        hourly = hourly if hourly is not None else fetch_open_meteo(lat, lon)
        times, M = om_to_matrix(hourly)
    except Exception as exc:
        return {"available": False, "reason": f"Free modelled air-quality feed unavailable: {str(exc)[:120]}"}
    anchor = (issued_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    anchor = pd.Timestamp(anchor.replace(minute=0, second=0, microsecond=0))
    # Training row at index t uses hours < t+1 (issued = t0 + t + 1h), so t = last full hour.
    pos = np.where(times == anchor - pd.Timedelta(hours=1))[0]
    if not len(pos):
        return {"available": False, "reason": "Modelled feed does not cover the current hour."}
    t = int(pos[0])
    f = features_at(M, t, anchor, lat, lon)
    if f is None:
        return {"available": False, "reason": "Modelled feed is incomplete for the last 72 hours."}
    pred = portable_predict(artifact, f)
    if not math.isfinite(pred):
        return {"available": False, "reason": "Modelled-input model returned a non-finite value."}
    return {"available": True, "modelled_input": True, "experimental": True,
            "current_aqi": round(f["aqi_current"], 1),
            "predicted_aqi": round(max(0.0, min(500.0, pred)), 1),
            "issued_at": anchor.isoformat().replace("+00:00", "Z"),
            "target_at": (anchor + timedelta(hours=24)).isoformat().replace("+00:00", "Z"),
            "basis": "Open-Meteo CAMS modelled air quality at the station location, calibrated to sensor AQI",
            "confidence": region_confidence(float(lat), float(lon), report),
            "validation": report.get("note", "")}


# ---------------------------------------------------------------- history + training

def _station_coords(history_path: Path = DEFAULT_HISTORY) -> dict[int, tuple[float, float]]:
    out: dict[int, tuple[float, float]] = {}
    with gzip.open(history_path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            r = json.loads(line)
            out.setdefault(int(r["station_id"]), (round(float(r["latitude"]), 3),
                                                  round(float(r["longitude"]), 3)))
    return out


def update_open_meteo_history(path: Path = OM_HISTORY_PATH, history_path: Path = DEFAULT_HISTORY,
                              *, start: str = "2026-10-01", batch: int = 10,
                              max_seconds: float = 900) -> dict:
    """Fetch/extend the free Open-Meteo hourly history for every station in the sensor history.

    Each batch starts two days before its stations' last stored hour, so a batch that failed on an
    earlier run is caught up next time. Network errors skip the batch instead of aborting the run.
    """
    import requests
    coords = _station_coords(history_path)
    store = {"time": [], "stations": {}}
    if Path(path).exists():
        store = json.loads(gzip.open(path, "rt", encoding="utf-8").read())
    end_date = (datetime.now(timezone.utc) - timedelta(hours=6)).strftime("%Y-%m-%d")

    def last_valid(sid: int) -> str:
        row = store["stations"].get(str(sid))
        if not row or not store["time"]:
            return start
        arr = row.get(OM_KEYS["pm25"], [])
        for i in range(len(arr) - 1, -1, -1):
            if arr[i] is not None:
                return max(start, (pd.Timestamp(store["time"][i]) - pd.Timedelta(days=2)).strftime("%Y-%m-%d"))
        return start

    ids = sorted(coords)
    t0 = time.time()
    new: dict[int, dict] = {}
    failed = 0
    session = requests.Session()
    for i in range(0, len(ids), batch):
        if time.time() - t0 > max_seconds:
            break
        b = ids[i:i + batch]
        params = {"latitude": ",".join(str(coords[s][0]) for s in b),
                  "longitude": ",".join(str(coords[s][1]) for s in b),
                  "hourly": OM_HOURLY, "start_date": min(last_valid(s) for s in b),
                  "end_date": end_date, "timezone": "UTC"}
        data = None
        for attempt in range(4):
            try:
                r = session.get(OM_URL, params=params, timeout=90)
                if r.status_code == 200:
                    data = r.json()
                    break
            except (requests.RequestException, ValueError):
                pass
            time.sleep(10 * (attempt + 1))
        if data is None:
            failed += 1
            continue
        data = data if isinstance(data, list) else [data]
        for s, item in zip(b, data):
            new[s] = item["hourly"]
        time.sleep(1.2)
    if not new:
        return {"updated": 0, "failed_batches": failed}
    times = sorted(set(store["time"]) | {t for h in new.values() for t in h["time"]})
    idx = {t: i for i, t in enumerate(times)}
    stations = {}
    for s in ids:
        key = str(s)
        row = {"lat": coords[s][0], "lon": coords[s][1]}
        old = store["stations"].get(key, {})
        for p in POLLUTANTS:
            k = OM_KEYS[p]
            arr = [None] * len(times)
            for t, v in zip(store["time"], old.get(k, [])):
                arr[idx[t]] = v
            if s in new:
                for t, v in zip(new[s]["time"], new[s][k]):
                    arr[idx[t]] = None if v is None else round(float(v), 2)
            row[k] = arr
        stations[key] = row
    store = {"time": times, "stations": stations}
    tmp = Path(str(path) + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as handle:
        json.dump(store, handle, separators=(",", ":"))
    tmp.replace(path)  # atomic: an interrupted run never leaves a truncated history
    return {"updated": len(new), "failed_batches": failed, "hours": len(times), "end": times[-1]}


def _om_matrix(store: dict, sids: list[int], t0: pd.Timestamp, n_hours: int) -> np.ndarray:
    times = pd.to_datetime(store["time"], utc=True)
    off = int((times[0] - t0) / pd.Timedelta(hours=1))
    M = np.full((len(POLLUTANTS), len(sids), n_hours), np.nan, np.float32)
    for j, s in enumerate(sids):
        row = store["stations"].get(str(s))
        if not row:
            continue
        for p, name in enumerate(POLLUTANTS):
            v = np.array([np.nan if x is None else x for x in row[OM_KEYS[name]]], np.float32)
            if name == "co":
                v = v / 1000.0
            lo, hi = max(0, off), min(n_hours, off + len(v))
            if hi > lo:
                M[p, j, lo:hi] = v[lo - off:hi - off]
    return M


def _mae(a, b) -> float:
    return float(np.mean(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def _score(test: pd.DataFrame, pred: np.ndarray, calibrated: np.ndarray) -> dict:
    y = test["target"].to_numpy(float)
    base = {"persistence_mae": _mae(y, test["aqi_current"]),
            "three_day_mean_mae": _mae(y, test["aqi_3day_mean"]),
            "calibrated_linear_mae": _mae(y, calibrated)}
    best = min(base.values())
    model = _mae(y, pred)
    out = {"samples": int(len(test)), "stations": int(test["station_id"].nunique()),
           "model_mae": round(model, 3), "best_baseline_mae": round(best, 3),
           "improvement_over_best_baseline_pct": round((best - model) / best * 100, 3)}
    out.update({k: round(v, 3) for k, v in base.items()})
    return out


def train_modelled(history_path: Path = DEFAULT_HISTORY, om_path: Path = OM_HISTORY_PATH, *,
                   model_path: Path = MOD_MODEL_PATH, report_path: Path = MOD_REPORT_PATH) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    import station_experimental as se
    from station_experimental import export_portable, portable_delta

    sids, t0, S = se._hourly_matrix(Path(history_path))
    store = json.loads(gzip.open(om_path, "rt", encoding="utf-8").read())
    O = _om_matrix(store, sids, t0, S.shape[2])
    sensor = se.build_frame(matrix=(sids, t0, S))[["station_id", "issued_at", "target"]]
    inputs = se.build_frame(matrix=(sids, t0, O)).drop(columns=["target"])
    frame = inputs.merge(sensor, on=["station_id", "issued_at"])
    coords = {s: (store["stations"][str(s)]["lat"], store["stations"][str(s)]["lon"])
              for s in sids if str(s) in store["stations"]}
    frame["lat"] = frame["station_id"].map(lambda s: coords[s][0])
    frame["lon"] = frame["station_id"].map(lambda s: coords[s][1])
    feats = list(MOD_FEATURES)
    if len(frame) < 5000 or frame["station_id"].nunique() < 50:
        report = {"status": "insufficient_data", "forecast_enabled": False, "samples": int(len(frame))}
        Path(report_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    split = frame["issued_at"].quantile(0.8)
    cutoff = split - pd.Timedelta(hours=48)
    ids = sorted(frame["station_id"].unique())
    held = set(ids[-int(math.ceil(len(ids) * 0.2)):])
    def daily(d):
        return d[d["issued_at"].dt.hour == (d["station_id"] % 4) * 6]

    def fit_eval(train, test):
        model = HistGradientBoostingRegressor(**MODEL_KWARGS).fit(train[feats], train["target"])
        cal = LinearRegression().fit(train[["aqi_current", "aqi_3day_mean"]], train["target"])
        return model, _score(test, model.predict(test[feats]),
                             cal.predict(test[["aqi_current", "aqi_3day_mean"]]))

    results = {}
    splits = {
        "temporal_holdout": (frame[frame["issued_at"] < cutoff], daily(frame[frame["issued_at"] >= split])),
        "station_holdout": (frame[~frame["station_id"].isin(held) & (frame["issued_at"] < cutoff)],
                            daily(frame[frame["station_id"].isin(held) & (frame["issued_at"] >= split)])),
    }
    for name, (tr, te) in splits.items():
        _, results[name] = fit_eval(tr, te)
    # Leave-one-region-out stress test: 8 spatial clusters, each fully unseen in training.
    from sklearn.cluster import KMeans
    uniq = frame.drop_duplicates("station_id")[["station_id", "lat", "lon"]].copy()
    uniq["cluster"] = KMeans(8, random_state=0, n_init=5).fit_predict(uniq[["lat", "lon"]])
    cl = dict(zip(uniq["station_id"], uniq["cluster"]))
    frame["cluster"] = frame["station_id"].map(cl)
    regions = []
    for c in range(8):
        tr = frame[(frame["cluster"] != c) & (frame["issued_at"] < cutoff)]
        te = daily(frame[(frame["cluster"] == c) & (frame["issued_at"] >= split)])
        if len(te) < 20:
            continue
        _, sc = fit_eval(tr, te)
        regions.append({"cluster": c, "mean_lat": round(float(uniq[uniq.cluster == c].lat.mean()), 1),
                        "mean_lon": round(float(uniq[uniq.cluster == c].lon.mean()), 1),
                        "stations": sc["stations"], "model_mae": sc["model_mae"],
                        "best_baseline_mae": sc["best_baseline_mae"],
                        "improvement_pct": sc["improvement_over_best_baseline_pct"]})
    # Within-region test: hold out ~20% of each region's own stations (the region stays in training).
    rng = np.random.RandomState(0)
    within = []
    for c in range(8):
        ids_c = sorted(uniq.loc[uniq["cluster"] == c, "station_id"])
        held_c = set(rng.choice(ids_c, max(2, len(ids_c) // 5), replace=False))
        tr = frame[~frame["station_id"].isin(held_c) & (frame["issued_at"] < cutoff)]
        te = daily(frame[frame["station_id"].isin(held_c) & (frame["issued_at"] >= split)])
        if len(te) < 20:
            continue
        _, sc = fit_eval(tr, te)
        within.append({"cluster": c, "mean_lat": round(float(uniq[uniq.cluster == c].lat.mean()), 2),
                       "mean_lon": round(float(uniq[uniq.cluster == c].lon.mean()), 2),
                       "stations": len(ids_c), "test_samples": sc["samples"],
                       "model_mae": sc["model_mae"], "best_baseline_mae": sc["best_baseline_mae"],
                       "improvement_pct": sc["improvement_over_best_baseline_pct"],
                       "confidence": "standard" if sc["improvement_over_best_baseline_pct"] >= 5 else "lower"})
    results["within_region"] = within
    results["leave_one_region_out"] = {"regions": regions,
                                      "regions_beating_baseline": sum(r["improvement_pct"] > 0 for r in regions),
                                      "regions_tested": len(regions)}
    gains = [results[k]["improvement_over_best_baseline_pct"] for k in ("temporal_holdout", "station_holdout")]
    # Never promoted past "experimental": nine test days, one season, mixed regional results.
    status = STATUS if all(g > 0 for g in gains) else "baseline_not_beaten"
    report = {
        "schema_version": 1, "status": status, "forecast_enabled": status == STATUS,
        "model": "HistGradientBoostingRegressor (squared error, depth 3, 300 iterations, lr 0.05) "
                 "on Open-Meteo CAMS modelled inputs + station lat/lon; target is the station's sensor AQI 24 h later",
        "features": feats, "forecast_horizon_hours": 24,
        "baselines": "persistence of the modelled AQI, 3-day mean of the modelled AQI, and a "
                     "linear recalibration of both fit on the same training rows",
        **results,
        "temporal_split_utc": split.isoformat(),
        "history_start_utc": frame["issued_at"].min().isoformat(),
        "history_end_utc": frame["issued_at"].max().isoformat(),
        "stations": int(len(ids)), "training_rows": int(len(frame)),
        "note": ("Experimental. Inputs are free modelled air-quality data (Open-Meteo/CAMS) at the station "
                 "location, not the station's own sensors. Validated against sensor AQI on later dates and on unseen "
                 "stations, but on only about nine test days of one season. In a leave-one-region-out stress test "
                 "it beat the baselines in some regions and not others (see leave_one_region_out), so treat it as a rough estimate. "
                 "Not an official CPCB forecast."),
    }
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if report["forecast_enabled"]:
        fitted = HistGradientBoostingRegressor(**MODEL_KWARGS).fit(frame[feats], frame["target"])
        artifact = {"model": export_portable(fitted), "features": feats,
                    "validation_status": status, "report": Path(report_path).name}
        probe = frame[feats].sample(200, random_state=0)
        got = np.array([portable_delta(artifact["model"], [float(v) for v in r]) for r in probe.to_numpy(float)])
        if not np.allclose(fitted.predict(probe), got, atol=1e-6):
            raise RuntimeError("Portable model export does not match scikit-learn.")
        Path(model_path).write_text(json.dumps(artifact), encoding="utf-8")
    elif Path(model_path).exists():
        Path(model_path).unlink()
    return report


if __name__ == "__main__":
    import sys
    if "--fetch" in sys.argv:
        print(json.dumps(update_open_meteo_history()))
    print(json.dumps(train_modelled(), indent=2))
