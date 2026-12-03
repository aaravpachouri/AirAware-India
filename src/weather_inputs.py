"""Weather forecast inputs for the multi-day station models (Open-Meteo, free, keyless).

Training uses Open-Meteo's *previous runs* archive (boundary-layer height is not archived per lead, so
sunlight, cloud and pressure stand in for mixing): the weather forecast that was
issued `lead` days before each hour, so the model only ever sees weather it could
have known at issue time, with the real forecast error for that lead. Live use
reads the current Open-Meteo forecast for the station. Values are averaged over the
24 hours ending at the target time, matching how the AQI target is defined.
Open-Meteo data is CC BY 4.0; ERA5/IFS/ICON/GFS sources apply.
"""
from __future__ import annotations

import gzip
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
WEATHER_PATH = ROOT / "data" / "weather_forecast_history.json.gz"
PREV_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LIVE_URL = "https://api.open-meteo.com/v1/forecast"
VARS = ("wind_speed_10m", "wind_direction_10m", "precipitation", "shortwave_radiation",
        "cloud_cover", "surface_pressure", "temperature_2m", "relative_humidity_2m")
LEADS = (0, 1, 2, 3, 4)
GRID = 0.5
BLOCK = 3  # hours per stored block
WEATHER_FEATURES = ("w_wind", "w_u", "w_v", "w_precip", "w_rad", "w_cloud", "w_pres", "w_temp", "w_rh",
                    "w_d_wind", "w_d_pres", "w_d_temp", "w_d_precip")


def cell_of(lat: float, lon: float) -> tuple[float, float]:
    return (round(float(lat) / GRID) * GRID, round(float(lon) / GRID) * GRID)


def cell_key(cell) -> str:
    return f"{cell[0]:.2f},{cell[1]:.2f}"


def _col(var: str, lead: int) -> str:
    return var if lead == 0 else f"{var}_previous_day{lead}"


def _get(url: str, params: dict, tries: int = 5) -> object:
    for i in range(tries):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 and "Minutely" in r.text:
            time.sleep(62)
            continue
        if r.status_code == 429:
            raise RuntimeError("Open-Meteo rate limit: " + r.text[:100])
        if r.status_code >= 500:
            time.sleep(5 * 2 ** i)
            continue
        r.raise_for_status()
    raise RuntimeError(f"Open-Meteo request failed: {r.status_code} {r.text[:120]}")


def _blocks(values) -> list:
    v = np.array([np.nan if x is None else float(x) for x in values], np.float64)
    n = len(v) // BLOCK * BLOCK
    with np.errstate(all="ignore"):
        out = np.nanmean(v[:n].reshape(-1, BLOCK), axis=1)
    return [None if not math.isfinite(x) else round(float(x), 2) for x in out]


def fetch_cells(cells, start: str, end: str, store: dict | None = None, batch: int = 5) -> dict:
    """Fetch hourly previous-run weather for grid cells; keep 3-hour block means."""
    store = store or {"start": start, "block_hours": BLOCK, "cells": {}}
    cols = [_col(v, l) for v in VARS for l in LEADS]
    todo = [c for c in cells if cell_key(c) not in store["cells"]]
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        data = _get(PREV_URL, {"latitude": ",".join(str(c[0]) for c in part),
                               "longitude": ",".join(str(c[1]) for c in part),
                               "start_date": start, "end_date": end, "timezone": "UTC",
                               "hourly": ",".join(cols)})
        data = data if isinstance(data, list) else [data]
        for c, d in zip(part, data):
            h = d["hourly"]
            stored = {col: _blocks(h.get(col, [])) for col in cols if "wind_direction" not in col}
            for ld in LEADS:  # wind as u/v components: block means of a compass angle are meaningless
                sp = np.array([np.nan if x is None else x for x in h.get(_col("wind_speed_10m", ld), [])], float)
                dr = np.radians(np.array([np.nan if x is None else x for x in h.get(_col("wind_direction_10m", ld), [])], float))
                stored[_col("wind_u", ld)] = _blocks(list(-sp * np.sin(dr)))
                stored[_col("wind_v", ld)] = _blocks(list(-sp * np.cos(dr)))
            store["cells"][cell_key(c)] = stored
            store["end"] = max(store.get("end", ""), h["time"][-1])
        time.sleep(9)
    return store


def save_store(store: dict, path: Path = WEATHER_PATH) -> None:
    tmp = Path(str(path) + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(store, f, separators=(",", ":"))
    tmp.replace(path)


def load_store(path: Path = WEATHER_PATH) -> dict:
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"cells": {}}


def weather_table(cols: dict, horizon: int, lead: int | None = None) -> pd.DataFrame:
    """Weather features for every issue block of one cell, indexed by issue block.

    Row i describes issue time = end of block i. Target window = the 24h ending at
    issue + 24h*horizon, taken from the forecast issued `lead` days ahead (default:
    the horizon). Current window = the 24h ending at issue (lead-0 series).
    """
    lead = horizon if lead is None else lead
    per_day = 24 // BLOCK

    def series(var, ld):
        a = cols.get(_col(var, ld)) or []
        return pd.Series([np.nan if x is None else x for x in a], dtype="float64")

    def roll(var, ld, fn="mean"):
        s = series(var, ld)
        r = s.rolling(per_day, min_periods=per_day // 2 + 1)
        return (r.sum() * BLOCK) if fn == "sum" else r.mean()

    def at_target(s):
        return s.shift(-per_day * horizon)

    ws = at_target(roll("wind_speed_10m", lead))
    out = pd.DataFrame({"w_wind": ws, "w_u": at_target(roll("wind_u", lead)), "w_v": at_target(roll("wind_v", lead)),
                        "w_precip": at_target(roll("precipitation", lead, "sum")),
                        "w_rad": at_target(roll("shortwave_radiation", lead)),
                        "w_cloud": at_target(roll("cloud_cover", lead)),
                        "w_pres": at_target(roll("surface_pressure", lead)),
                        "w_temp": at_target(roll("temperature_2m", lead)),
                        "w_rh": at_target(roll("relative_humidity_2m", lead))})
    out["w_d_wind"] = out["w_wind"] - roll("wind_speed_10m", 0)
    out["w_d_pres"] = out["w_pres"] - roll("surface_pressure", 0)
    out["w_d_temp"] = out["w_temp"] - roll("temperature_2m", 0)
    out["w_d_precip"] = out["w_precip"] - roll("precipitation", 0, "sum")
    return out[list(WEATHER_FEATURES)]


def live_weather_columns(lat: float, lon: float, session=None) -> tuple[dict, pd.Timestamp]:
    """Current Open-Meteo forecast as block-mean series; the same series stands in for every lead."""
    get = (session or requests).get
    r = get(LIVE_URL, params={"latitude": lat, "longitude": lon, "past_days": 2, "forecast_days": 8,
                              "timezone": "UTC", "hourly": ",".join(VARS)}, timeout=20)
    r.raise_for_status()
    h = r.json()["hourly"]
    t0 = pd.Timestamp(h["time"][0], tz="UTC")
    cols = {}
    for v in VARS:
        b = _blocks(h[v])
        for ld in LEADS:
            cols[_col(v, ld)] = b
    sp = np.array([np.nan if x is None else x for x in h["wind_speed_10m"]], float)
    dr = np.radians(np.array([np.nan if x is None else x for x in h["wind_direction_10m"]], float))
    for ld in LEADS:
        cols[_col("wind_u", ld)] = _blocks(list(-sp * np.sin(dr)))
        cols[_col("wind_v", ld)] = _blocks(list(-sp * np.cos(dr)))
    return cols, t0


def fetch_all(start: str, end: str, path: Path = WEATHER_PATH, om_path: Path | None = None) -> dict:
    """Fetch every station grid cell (resumable; Open-Meteo's free tier is rate limited, so run in pieces)."""
    om = json.load(gzip.open(om_path or ROOT / "data" / "open_meteo_station_history.json.gz", "rt"))
    cells = sorted({cell_of(v["lat"], v["lon"]) for v in om["stations"].values()})
    store = load_store(path)
    store.setdefault("start", start)
    store.setdefault("block_hours", BLOCK)
    for i in range(0, len(cells), 5):
        store = fetch_cells(cells[:i + 5], store["start"], end, store, batch=5)
        save_store(store, path)
    return store


if __name__ == "__main__":
    import sys
    print(len(fetch_all(sys.argv[1], sys.argv[2])["cells"]), "cells")
