"""Sensor fetches run concurrently but give the same result as before."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import live_air

NOW = datetime(2026, 11, 10, 12, tzinfo=timezone.utc)
SENSORS = [
    {"id": 1, "parameter": {"name": "pm2.5", "units": "µg/m³"}},
    {"id": 2, "parameter": {"name": "pm10", "units": "µg/m³"}},
    {"id": 3, "parameter": {"name": "no2", "units": "ppb"}},
    {"id": 4, "parameter": {"name": "so2", "units": "ppb"}},
    {"id": 5, "parameter": {"name": "o3", "units": "ppb"}},
    {"id": 6, "parameter": {"name": "temperature", "units": "c"}},
]
VALUES = {1: 30.0, 2: 60.0, 3: 12.0, 4: 6.0, 5: 20.0, 6: 25.0}


def records(value):
    return {"results": [
        {"datetimeFrom": {"utc": (NOW - timedelta(hours=h)).isoformat()}, "value": value}
        for h in range(1, 20)
    ]}


def run(monkeypatch, fake_get):
    monkeypatch.setattr(live_air, "get_location", lambda i: {"name": "T", "sensors": SENSORS})
    monkeypatch.setattr(live_air, "_get", fake_get)
    return live_air.get_cpcb_averaged_air_quality(1, None, now=NOW)


def test_requests_overlap_and_are_much_faster_than_serial(monkeypatch):
    active, peak = [0], [0]
    lock = threading.Lock()

    def slow_get(endpoint, params=None):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.2)
        with lock:
            active[0] -= 1
        return records(VALUES[int(endpoint.split("/")[2])])

    start = time.time()
    run(monkeypatch, slow_get)
    elapsed = time.time() - start
    assert peak[0] > 1
    assert elapsed < 0.2 * 5 * 0.8  # five pollutant sensors, serial would be 1.0 s


def test_only_pollutant_sensors_are_requested(monkeypatch):
    seen = []

    def get(endpoint, params=None):
        seen.append(int(endpoint.split("/")[2]))
        return records(VALUES[seen[-1]])

    run(monkeypatch, get)
    assert sorted(seen) == [1, 2, 3, 4, 5]  # temperature sensor 6 is skipped


def test_result_matches_serial_reference_and_failures_stay_per_sensor(monkeypatch):
    def get(endpoint, params=None):
        sid = int(endpoint.split("/")[2])
        if sid == 3:
            raise RuntimeError("rate limited")
        return records(VALUES[sid])

    result = run(monkeypatch, get)
    diag = result["sensor_diagnostics"]
    assert diag["no2"]["requests_succeeded"] == 0
    assert "rate limited" in diag["no2"]["errors"][0]
    assert diag["pm25"]["valid_records_parsed"] == 19
    assert result["coverage"]["pm25"]["valid_hours_in_24h"] == 19
    assert [o["sensor_id"] for o in result["hourly_observations"] if o["pollutant"] == "pm25"] == [1] * 19


def test_single_sensor_station_does_not_need_a_pool(monkeypatch):
    monkeypatch.setattr(live_air, "get_location", lambda i: {"name": "T", "sensors": SENSORS[:1]})
    monkeypatch.setattr(live_air, "_get", lambda e, params=None: records(30.0))
    assert live_air.get_cpcb_averaged_air_quality(1, None, now=NOW)["coverage"]["pm25"]["valid_hours_in_24h"] == 19
