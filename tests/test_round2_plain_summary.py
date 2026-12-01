"""Tests for the plain-language summary (offline, pure functions and CLI)."""
import math
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import plain_summary as ps
from live_air import get_aqi_category
import monthly_station_forecast as monthly


@pytest.mark.parametrize("aqi", list(range(0, 501, 1)))
def test_category_matches_live_air_and_monthly_for_every_integer(aqi):
    assert ps.band_for(aqi)[0] == get_aqi_category(aqi) == monthly._category(aqi)


@pytest.mark.parametrize("aqi,expected", [(50.0, "Good"), (50.01, "Satisfactory"), (400.5, "Severe"), (1e9, "Severe")])
def test_fractional_and_huge_values(aqi, expected):
    assert ps.band_for(aqi)[0] == expected


@pytest.mark.parametrize("bad", [None, float("nan")])
def test_unavailable_aqi_is_clean(bad):
    r = ps.summarize_air(bad, age_hours=1, subindices={"pm25": 100}, tomorrow=120)
    assert r["category"] == "Unavailable"
    assert r["trust_level"] == "none"
    assert r["main_pollutant"] is None and r["outlook_line"] is None
    assert "could not be estimated" in r["headline"]


def test_negative_aqi_is_treated_as_zero_good():
    assert ps.band_for(-5)[0] == "Good"


def test_sensitive_note_appears_only_when_needed():
    assert ps.summarize_air(30, age_hours=1)["sensitive_note"] is None
    assert "asthma" in ps.summarize_air(150, age_hours=1)["sensitive_note"]
    for aqi in (350, 450):
        assert ps.summarize_air(aqi, age_hours=1)["sensitive_note"]


def test_advice_gets_more_cautious_with_higher_aqi():
    words = [ps.band_for(v)[1] for v in (25, 75, 150, 250, 350, 450)]
    assert len(set(words)) == 6
    assert "Avoid" in words[-1]


@pytest.mark.parametrize("age,basis,level", [
    (0.2, "hourly", "high"), (6, "hourly", "high"), (7, "hourly", "medium"),
    (3, "snapshot", "medium"), (24, "hourly", "medium"), (25, "hourly", "low"),
    (25, "snapshot", "low"), (None, "hourly", "low"), (float("nan"), "hourly", "low"),
    (-1, "hourly", "low"),
])
def test_trust_levels(age, basis, level):
    assert ps.trust_level(age, basis)[0] == level


def test_trust_line_never_claims_official_data():
    for age in (0.5, 3, 10, 30, None):
        text = ps.trust_level(age)[1].lower()
        assert "official cpcb" not in text or "not an official" in text


@pytest.mark.parametrize("age,expected", [(0.5, "30 minutes"), (1, "1 hour"), (5.4, "5 hours"), (60, "2 days")])
def test_age_text(age, expected):
    assert ps._age_text(age) == expected


def test_age_text_singular_minute():
    assert ps._age_text(0.001) == "1 minute"


def test_main_pollutant_picks_highest_finite_value():
    assert ps.main_pollutant({"pm25": 120, "no2": 60, "o3": 300}) == "ozone (O3)"
    assert ps.main_pollutant({"pm25": float("nan"), "no2": 60}) == "nitrogen dioxide (NO2)"
    assert ps.main_pollutant({"pm25": "x", "no2": None}) is None
    assert ps.main_pollutant({}) is None and ps.main_pollutant(None) is None


def test_unknown_pollutant_name_is_shown_uppercased():
    assert ps.main_pollutant({"xyz": 5}) == "XYZ"


@pytest.mark.parametrize("now,tomorrow,word", [(100, 104, "same"), (100, 96, "same"), (100, 60, "better"), (100, 180, "worse")])
def test_outlook_direction(now, tomorrow, word):
    assert word in ps.outlook_line(now, tomorrow)


def test_outlook_names_tomorrows_category():
    assert "category Poor" in ps.outlook_line(100, 250)


@pytest.mark.parametrize("a,t", [(None, 1), (1, None), ("x", 1), (1, float("inf")), (float("nan"), 1)])
def test_outlook_returns_none_for_unusable_input(a, t):
    assert ps.outlook_line(a, t) is None


def test_summary_text_has_every_part_in_order():
    r = ps.summarize_air(180, age_hours=2, subindices={"pm25": 180}, tomorrow=150)
    lines = r["text"].split("\n")
    assert lines[0] == r["headline"]
    assert lines[1] == r["advice"]
    assert any(l.startswith("Main driver") for l in lines)
    assert any(l.startswith("Trust:") for l in lines)
    assert lines[-1].startswith("Tomorrow")


def test_error_messages_are_plain_and_specific():
    for key, text in ps.ERRORS.items():
        assert text.endswith(".") and len(text) > 30, key
        assert "traceback" not in text.lower() and "exception" not in text.lower()
    assert ps.explain_error("nope").startswith("Something went wrong")
    assert "OPENAQ_API_KEY" in ps.explain_error("api_key_missing")


def run_cli(*args):
    return subprocess.run([sys.executable, str(ROOT / "src" / "plain_summary.py"), *args],
                          capture_output=True, text=True, timeout=30)


def test_cli_prints_summary_and_exits_zero():
    r = run_cli("--aqi", "310", "--age", "40", "--basis", "snapshot")
    assert r.returncode == 0
    assert "Very Poor" in r.stdout and "Trust: low" in r.stdout


def test_cli_error_mode():
    r = run_cli("--error", "stale")
    assert r.returncode == 0 and "more than a day old" in r.stdout


def test_cli_rejects_bad_subindex_and_unknown_error():
    assert run_cli("--aqi", "100", "--subindex", "pm25=abc").returncode == 2
    assert run_cli("--error", "bogus").returncode == 2


def test_cli_without_aqi_says_unavailable():
    r = run_cli()
    assert r.returncode == 0 and "could not be estimated" in r.stdout


def test_dashboard_wires_the_summary_in():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    compile(src, "app.py", "exec")
    assert "from plain_summary import explain_error, summarize_air" in src
    assert 'explain_error("no_stations")' in src
    assert "Unable to retrieve monitoring data." not in src
