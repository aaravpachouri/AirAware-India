"""Live accuracy tracking for the experimental modelled-input forecast.

Each run (1) logs a forecast for every station that has fresh free Open-Meteo input, and (2) scores
earlier forecasts whose target hour is now covered by sensor history, against the persistence
baseline (the AQI at issue time). Only forecasts logged within two hours of their issue time count,
so nothing is backfilled. Results are experimental: a short rolling window of live data.
"""
from __future__ import annotations

import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import station_experimental as se
from station_forecast import DEFAULT_HISTORY
from station_modelled import OM_HISTORY_PATH, MOD_MODEL_PATH, MOD_REPORT_PATH, OM_KEYS, POLLUTANTS, \
    predict_modelled_forecast, station_arrays, om_to_matrix

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "data" / "forecast_accuracy_ledger.jsonl"
REPORT = ROOT / "reports" / "forecast_accuracy.json"
WINDOW_DAYS = 14


def _read_ledger(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def log_predictions(now: datetime, *, om_path: Path = OM_HISTORY_PATH, ledger: Path = LEDGER,
                    model_path: Path = MOD_MODEL_PATH, report_path: Path = MOD_REPORT_PATH) -> int:
    store = json.loads(gzip.open(om_path, "rt", encoding="utf-8").read())
    times = store["time"]
    anchor = pd.Timestamp(now.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0))
    last_hour = (anchor - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M")
    if last_hour not in times:
        return 0
    cut = times.index(last_hour) + 1
    rows = _read_ledger(ledger)
    latest = {}
    for r in rows:
        latest[r["station_id"]] = max(latest.get(r["station_id"], ""), r["issued_at"])
    added = []
    for sid, row in store["stations"].items():
        prev = latest.get(int(sid))
        if prev and pd.Timestamp(prev) > anchor - pd.Timedelta(hours=20):
            continue
        hourly = {"time": times[max(0, cut - 120):cut]}
        for p in POLLUTANTS:
            hourly[OM_KEYS[p]] = row[OM_KEYS[p]][max(0, cut - 120):cut]
        out = predict_modelled_forecast(row["lat"], row["lon"], issued_at=anchor.to_pydatetime(),
                                        hourly=hourly, model_path=model_path, report_path=report_path)
        if not out.get("available"):
            continue
        added.append({"station_id": int(sid), "issued_at": out["issued_at"], "target_at": out["target_at"],
                      "predicted": out["predicted_aqi"], "persistence": out["current_aqi"],
                      "logged_at": now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                      "live": True, "actual": None})
    if added:
        Path(ledger).parent.mkdir(parents=True, exist_ok=True)
        with open(ledger, "a", encoding="utf-8") as h:
            for r in added:
                h.write(json.dumps(r, separators=(",", ":")) + "\n")
    return len(added)


def score(*, history_path: Path = DEFAULT_HISTORY, ledger: Path = LEDGER, report: Path = REPORT,
          now: datetime | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    rows = _read_ledger(ledger)
    if Path(history_path).exists():
        sids, t0, S = se._hourly_matrix(Path(history_path))
        _, aqi = station_arrays(S)
        index = {s: i for i, s in enumerate(sids)}
        for r in rows:
            if r.get("actual") is not None or r["station_id"] not in index:
                continue
            col = int((pd.Timestamp(r["target_at"]) - pd.Timedelta(hours=1) - t0) / pd.Timedelta(hours=1))
            if 0 <= col < aqi.shape[1] and np.isfinite(aqi[index[r["station_id"]], col]):
                r["actual"] = round(float(aqi[index[r["station_id"]], col]), 1)
        Path(ledger).write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows), encoding="utf-8")
    since = (now - timedelta(days=WINDOW_DAYS)).isoformat()
    done = [r for r in rows if r.get("live") and r.get("actual") is not None and r["target_at"] >= since]
    out = {"generated_at": now.isoformat().replace("+00:00", "Z"), "window_days": WINDOW_DAYS,
           "logged_total": len(rows), "pending": sum(1 for r in rows if r.get("actual") is None),
           "scored": len(done),
           "note": "Experimental modelled-input forecasts, scored only against later sensor readings. "
                   "Short rolling window; not a validation."}
    if done:
        e_m = np.array([abs(r["predicted"] - r["actual"]) for r in done])
        e_p = np.array([abs(r["persistence"] - r["actual"]) for r in done])
        out.update({"model_mae": round(float(e_m.mean()), 2), "persistence_mae": round(float(e_p.mean()), 2),
                    "improvement_vs_persistence_pct": round(float((1 - e_m.mean() / e_p.mean()) * 100), 1),
                    "model_beats_persistence_pct": round(float((e_m < e_p).mean() * 100), 1),
                    "stations_scored": len({r["station_id"] for r in done}),
                    "first_target": min(r["target_at"] for r in done), "last_target": max(r["target_at"] for r in done)})
    Path(report).parent.mkdir(parents=True, exist_ok=True)
    Path(report).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    now = datetime.now(timezone.utc)
    print("logged", log_predictions(now))
    print(json.dumps(score(now=now), indent=2))
