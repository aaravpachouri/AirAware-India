import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import station_modelled as m
import station_experimental as se
import json


def _hourly(hours=170, pm25=60.0):
    times = pd.date_range("2026-11-20", periods=hours, freq="h")
    return {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
            "pm2_5": [pm25] * hours, "pm10": [pm25 * 1.5] * hours,
            "nitrogen_dioxide": [30.0] * hours, "sulphur_dioxide": [10.0] * hours,
            "carbon_monoxide": [500.0] * hours, "ozone": [40.0] * hours}


def test_om_matrix_units_and_shape():
    times, M = m.om_to_matrix(_hourly())
    assert M.shape == (6, 1, 170)
    assert abs(float(M[4, 0, 0]) - 0.5) < 1e-6  # CO ug/m3 -> mg/m3


def test_features_match_training_frame():
    times, M = m.om_to_matrix(_hourly())
    t = 120
    issued = times[t] + pd.Timedelta(hours=1)
    f = m.features_at(M, t, issued, 28.6, 77.2)
    frame = se.build_frame(matrix=([1], times[0], np.concatenate([M], axis=2)))
    row = frame[frame["issued_at"] == issued].iloc[0]
    for k in ("aqi_current", "aqi_lag_24h", "aqi_lag_48h", "pm25", "co", "aqi_change_24h"):
        assert abs(f[k] - float(row[k])) < 1e-4, k


def test_predict_available_and_incomplete_feed():
    hourly = _hourly()
    issued = pd.Timestamp(hourly["time"][130], tz="UTC").to_pydatetime()
    out = m.predict_modelled_forecast(28.6, 77.2, hourly=hourly, issued_at=issued)
    assert out["available"] and out["modelled_input"] and 0 <= out["predicted_aqi"] <= 500
    short = _hourly(hours=40)
    out = m.predict_modelled_forecast(28.6, 77.2, hourly=short,
                                      issued_at=pd.Timestamp(short["time"][35], tz="UTC").to_pydatetime())
    assert not out["available"]


def test_report_is_experimental_only():
    report = json.loads(m.MOD_REPORT_PATH.read_text())
    assert report["status"] in ("experimental_modelled_input", "baseline_not_beaten")
    assert report["forecast_enabled"] == (report["status"] == "experimental_modelled_input")
