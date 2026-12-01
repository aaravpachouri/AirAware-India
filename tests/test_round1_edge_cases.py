"""Edge-case tests for AQI aggregation, split safety and the trend fallback.

All tests are offline: no OpenAQ calls and no model files are loaded.
"""
from datetime import datetime, timedelta, timezone
import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cpcb_live_aqi import aggregate_hourly_observations
import evaluation_utils as eu
import monthly_station_forecast as monthly

NOW = datetime(2026, 11, 10, 12, tzinfo=timezone.utc)


def hourly(hours, value=20.0, sensor=None, skip=()):
    rows = []
    for off in range(1, hours + 1):
        if off in skip:
            continue
        row = {"timestamp": NOW - timedelta(hours=off) + timedelta(minutes=5), "value": value}
        if sensor is not None:
            row["sensor_id"] = sensor
        rows.append(row)
    return rows


def full_set(**over):
    data = {p: hourly(24) for p in ("pm25", "pm10", "no2", "so2", "co", "o3")}
    data.update(over)
    return data


# ---------- live aggregation ----------

def test_full_coverage_is_eligible_with_all_six_pollutants():
    r = aggregate_hourly_observations(full_set(), now=NOW)
    assert r["eligible"] is True and r["status"] == "eligible"
    assert sorted(r["eligible_pollutants"]) == ["co", "no2", "o3", "pm10", "pm25", "so2"]
    assert r["reasons"] == []


def test_three_gas_pollutants_without_particulates_are_not_eligible():
    data = {p: hourly(24) for p in ("no2", "so2", "co")}
    r = aggregate_hourly_observations(data, now=NOW)
    assert r["eligible"] is False
    assert any("PM2.5 or PM10" in why for why in r["reasons"])


def test_two_pollutants_only_is_not_eligible_even_with_pm():
    data = {p: hourly(24) for p in ("pm25", "pm10")}
    r = aggregate_hourly_observations(data, now=NOW)
    assert r["eligible"] is False
    assert any("three pollutants" in why for why in r["reasons"])


def test_exactly_16_hours_passes_and_15_fails():
    ok = aggregate_hourly_observations({"pm25": hourly(24, skip=range(17, 25))}, now=NOW)
    bad = aggregate_hourly_observations({"pm25": hourly(24, skip=range(16, 25))}, now=NOW)
    assert ok["coverage"]["pm25"]["valid_hours_in_24h"] == 16
    assert "pm25" in ok["averages"]
    assert bad["coverage"]["pm25"]["valid_hours_in_24h"] == 15
    assert "pm25" not in bad["averages"]


@pytest.mark.parametrize("bad_value", [-1, float("nan"), float("inf"), "abc", None])
def test_invalid_values_are_ignored_not_counted(bad_value):
    rows = hourly(24)
    rows[0] = {"timestamp": rows[0]["timestamp"], "value": bad_value}
    r = aggregate_hourly_observations({"pm25": rows}, now=NOW)
    assert r["coverage"]["pm25"]["valid_hours_in_24h"] == 23
    assert all(math.isfinite(v) for v in r["averages"].values())


def test_malformed_rows_do_not_crash():
    rows = hourly(24) + [{"value": 5}, {"timestamp": "not a date", "value": 5}, {}]
    r = aggregate_hourly_observations({"pm25": rows}, now=NOW)
    assert r["coverage"]["pm25"]["valid_hours_in_24h"] == 24


def test_readings_outside_the_24h_window_and_in_the_future_are_ignored():
    rows = hourly(24) + [
        {"timestamp": NOW - timedelta(hours=30), "value": 999},
        {"timestamp": NOW + timedelta(hours=2), "value": 999},
    ]
    r = aggregate_hourly_observations({"pm25": rows}, now=NOW)
    assert r["averages"]["pm25"] == pytest.approx(20.0)


def test_naive_and_iso_z_timestamps_are_treated_as_utc():
    rows = [
        {"timestamp": (NOW - timedelta(hours=off)).replace(tzinfo=None).isoformat(), "value": 10}
        for off in range(1, 13)
    ] + [
        {"timestamp": (NOW - timedelta(hours=off)).strftime("%Y-%m-%dT%H:%M:%SZ"), "value": 10}
        for off in range(13, 25)
    ]
    r = aggregate_hourly_observations({"pm25": rows}, now=NOW)
    assert r["coverage"]["pm25"]["valid_hours_in_24h"] >= 23


def test_two_sensors_in_one_hour_are_averaged_not_order_dependent():
    a = [{"timestamp": NOW - timedelta(hours=h) + timedelta(minutes=10), "value": 10, "sensor_id": 1}
         for h in range(1, 25)]
    b = [{"timestamp": NOW - timedelta(hours=h) + timedelta(minutes=20), "value": 30, "sensor_id": 2}
         for h in range(1, 25)]
    r1 = aggregate_hourly_observations({"pm25": a + b}, now=NOW)
    r2 = aggregate_hourly_observations({"pm25": b + a}, now=NOW)
    assert r1["averages"]["pm25"] == pytest.approx(20.0)
    assert r2["averages"]["pm25"] == pytest.approx(20.0)
    assert r1["coverage"]["pm25"]["valid_hours_in_24h"] == 24


def test_same_sensor_same_hour_keeps_the_latest_reading():
    rows = []
    for h in range(1, 25):
        rows.append({"timestamp": NOW - timedelta(hours=h) + timedelta(minutes=5), "value": 100, "sensor_id": 1})
        rows.append({"timestamp": NOW - timedelta(hours=h) + timedelta(minutes=10), "value": 40, "sensor_id": 1})
    r = aggregate_hourly_observations({"pm25": rows}, now=NOW)
    assert r["averages"]["pm25"] == pytest.approx(40.0)


def test_eight_hour_pollutant_uses_the_most_recent_consecutive_window():
    rows = []
    for off in range(1, 25):
        rows.append({"timestamp": NOW - timedelta(hours=off) + timedelta(minutes=5),
                     "value": 10 if off <= 8 else 90})
    r = aggregate_hourly_observations({"co": rows}, now=NOW)
    assert r["averages"]["co"] == pytest.approx(10.0)


def test_eight_hour_window_skips_a_gap_and_uses_older_complete_block():
    # Hours 1-3 present, gap at 4, then hours 5-20 present (16 consecutive).
    rows = hourly(20, value=50, skip=(4,))
    r = aggregate_hourly_observations({"o3": rows}, now=NOW)
    assert "o3" in r["averages"]


def test_empty_input_is_cleanly_ineligible():
    r = aggregate_hourly_observations({}, now=NOW)
    assert r["eligible"] is False
    assert r["averages"] == {}
    assert len(r["reasons"]) == 2


def test_unknown_pollutants_are_ignored():
    r = aggregate_hourly_observations({"pm1": hourly(24)}, now=NOW)
    assert "pm1" not in r["coverage"]


def test_window_bounds_are_reported_in_utc():
    r = aggregate_hourly_observations({}, now=NOW.astimezone(timezone(timedelta(hours=5, minutes=30))))
    assert r["window_end"].startswith("2026-11-10T12:00:00")
    assert r["window_start"].startswith("2026-11-09T12:00:00")


# ---------- evaluation splits ----------

def frame(n_dates=20, cities=("A", "B", "C", "D", "E")):
    rows = []
    for d in range(n_dates):
        for c in cities:
            rows.append({"Date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=d),
                         "City": c, "Next_Day_AQI": 100 + d})
    return pd.DataFrame(rows)


def test_chronological_split_has_a_one_day_gap_and_no_overlap():
    train, test, start = eu.chronological_split(frame())
    assert train["Date"].max() < start - pd.Timedelta(days=0)
    assert train["Date"].max() + pd.Timedelta(days=1) < test["Date"].min()
    assert set(train.index).isdisjoint(set(test.index))


@pytest.mark.parametrize("fraction", [0.0, 0.49, 1.0, 1.5, -1])
def test_chronological_split_rejects_bad_fractions(fraction):
    with pytest.raises(ValueError):
        eu.chronological_split(frame(), fraction)


def test_chronological_split_needs_four_dates():
    with pytest.raises(ValueError, match="four"):
        eu.chronological_split(frame(3))


def test_chronological_split_is_stable_for_shuffled_input():
    base = frame()
    t1, s1, c1 = eu.chronological_split(base)
    t2, s2, c2 = eu.chronological_split(base.sample(frac=1, random_state=3))
    assert c1 == c2 and len(t1) == len(t2) and len(s1) == len(s2)


def test_city_holdout_never_shares_cities():
    train, test, held = eu.city_holdout_split(frame())
    assert set(train["City"]).isdisjoint(set(test["City"]))
    assert sorted(held) == sorted(set(test["City"]))


def test_city_holdout_is_deterministic_for_a_seed_and_changes_with_it():
    a = eu.city_holdout_split(frame(), random_state=1)[2]
    b = eu.city_holdout_split(frame(), random_state=1)[2]
    assert a == b
    seen = {tuple(eu.city_holdout_split(frame(), random_state=s)[2]) for s in range(10)}
    assert len(seen) > 1


def test_city_holdout_rejects_single_city_and_bad_fraction():
    with pytest.raises(ValueError):
        eu.city_holdout_split(frame(cities=("A",)))
    with pytest.raises(ValueError):
        eu.city_holdout_split(frame(), test_fraction=1.2)


def test_load_ml_data_reports_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(eu, "DATA_PATH", tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError, match="data preparation"):
        eu.load_ml_data()


def test_load_ml_data_reports_missing_columns(tmp_path, monkeypatch):
    path = tmp_path / "ml.csv"
    pd.DataFrame({"Date": ["2026-01-01"], "City": ["A"]}).to_csv(path, index=False)
    monkeypatch.setattr(eu, "DATA_PATH", path)
    with pytest.raises(ValueError, match="missing required columns"):
        eu.load_ml_data()


# ---------- trend fallback ----------

def test_trend_reference_without_history_returns_clamped_current():
    assert monthly._trend_reference(900, [], 5) == 500.0
    assert monthly._trend_reference(-20, [], 5) == 0.0
    assert monthly._trend_reference(120, [], 5) == 120.0


@pytest.mark.parametrize("current,series", [
    (50, [(0, 500), (1, 0), (2, 500), (3, 0), (4, 500)]),
    (500, [(i, 10 * i) for i in range(7)]),
    (0, [(i, 500 - 100 * i) for i in range(6)]),
])
@pytest.mark.parametrize("horizon", [1, 3, 7, 14, 30, 90])
def test_trend_reference_always_stays_in_aqi_range(current, series, horizon):
    v = monthly._trend_reference(current, series, horizon)
    assert 0.0 <= v <= 500.0 and math.isfinite(v)


def test_trend_reference_ignores_nonfinite_history_values():
    series = [(0, 80), (1, float("nan")), (2, 90), (3, None), (4, 100)]
    v = monthly._trend_reference(100, series, 3)
    assert math.isfinite(v)


def test_trend_reference_reverts_toward_recent_median_over_time():
    series = [(i, 100) for i in range(7)]
    near = monthly._trend_reference(200, series, 1)
    far = monthly._trend_reference(200, series, 30)
    assert abs(far - 100) < abs(near - 100)


def test_trend_reference_flat_history_gives_flat_forecast():
    series = [(i, 120) for i in range(7)]
    values = {round(monthly._trend_reference(120, series, h), 6) for h in (1, 7, 30)}
    assert values == {120.0}


@pytest.mark.parametrize("value,label", [
    (0, "Good"), (50, "Good"), (51, "Satisfactory"), (100, "Satisfactory"),
    (101, "Moderate"), (200, "Moderate"), (201, "Poor"), (300, "Poor"),
    (301, "Very Poor"), (400, "Very Poor"), (401, "Severe"), (500, "Severe"),
])
def test_category_boundaries(value, label):
    assert monthly._category(value) == label
