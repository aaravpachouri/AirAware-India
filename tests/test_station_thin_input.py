import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from datetime import datetime, timedelta, timezone

import station_forecast as sf


def _obs(anchor, every_other_hour=True, pollutants=("pm25", "pm10")):
    rows = []
    for hours_back in range(1, 96):
        if every_other_hour and hours_back % 2:
            continue  # ~12 of 24 hours present: fails the 16-hour rule
        stamp = anchor - timedelta(hours=hours_back)
        for i, name in enumerate(pollutants):
            rows.append({"sensor_id": 100 + i, "pollutant": name,
                         "timestamp": stamp.isoformat(), "value": 90.0 + (hours_back % 5)})
    return rows


def test_thin_station_gets_labelled_experimental_forecast(tmp_path):
    anchor = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
    result = sf.predict_station_forecast(
        999001, issued_at=anchor, history_path=tmp_path / "none.jsonl.gz",
        additional_observations=_obs(anchor))
    assert result["available"] is True
    assert result["experimental"] is True
    assert result["thin_input"] is True
    assert 0 <= result["predicted_aqi"] <= 500


def test_full_coverage_station_is_not_marked_thin(tmp_path):
    anchor = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
    result = sf.predict_station_forecast(
        999002, issued_at=anchor, history_path=tmp_path / "none.jsonl.gz",
        additional_observations=_obs(anchor, every_other_hour=False,
                                     pollutants=("pm25", "pm10", "no2")))
    assert result["available"] is True
    assert result["thin_input"] is False


def test_pm_only_station_gets_thin_forecast_but_non_particulate_is_refused(tmp_path):
    anchor = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
    pm_only = sf.predict_station_forecast(
        999003, issued_at=anchor, history_path=tmp_path / "none.jsonl.gz",
        additional_observations=_obs(anchor, pollutants=("pm25",)))
    assert pm_only["available"] is True and pm_only["thin_input"] is True
    no_pm = sf.predict_station_forecast(
        999004, issued_at=anchor, history_path=tmp_path / "none.jsonl.gz",
        additional_observations=_obs(anchor, pollutants=("no2",)))
    assert no_pm["available"] is False


def test_history_index_is_reused_and_refreshed_when_file_changes(tmp_path):
    import gzip, json
    path = tmp_path / "h.jsonl.gz"
    def write(value):
        with gzip.open(path, "wt") as f:
            f.write(json.dumps({"station_id": 1, "sensor_id": 2, "pollutant": "pm25",
                                "timestamp": "2026-12-01T00:00:00Z", "value": value}) + "\n")
    write(10.0)
    assert sf.read_history(path, station_id=1)[0]["value"] == 10.0
    assert sf.read_history(path, station_id=2) == []
    write(55.5)
    assert sf.read_history(path, station_id=1)[0]["value"] == 55.5
