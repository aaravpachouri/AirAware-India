import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import forecast_showcase as fs  # noqa: E402


@pytest.fixture(scope="module")
def report():
    return fs.load_report()


@pytest.fixture(scope="module")
def predictions():
    return fs.load_predictions()


def test_headline_matches_readme_numbers(report):
    assert report["model_mae"] == 16.41
    assert report["persistence_mae"] == 18.81
    assert report["improvement_pct"] == 12.8
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "16.41" in readme and "18.81" in readme


def test_only_held_out_dates_are_offered(report, predictions):
    assert predictions["Date"].min() >= pd.Timestamp(report["test_start"])
    assert predictions["Date"].min() > pd.Timestamp(report["last_training_feature_date"])
    assert len(predictions) == report["test_rows"]


def test_report_matches_predictions(report, predictions):
    model_mae = (predictions["Predicted_next_day"] - predictions["Actual_next_day"]).abs().mean()
    base_mae = (predictions["AQI_today"] - predictions["Actual_next_day"]).abs().mean()
    assert model_mae == pytest.approx(report["model_mae"], abs=0.05)
    assert base_mae == pytest.approx(report["persistence_mae"], abs=0.05)
    assert predictions["City"].nunique() == report["cities"]


def test_pick_example_and_closer(predictions):
    row = predictions.iloc[0]
    ex = fs.pick_example(predictions, row["City"], row["Date"])
    assert ex["forecast"] == row["Predicted_next_day"]
    assert ex["closer"] in {"model", "baseline", "tie"}
    with pytest.raises(KeyError):
        fs.pick_example(predictions, "Atlantis", "2020-01-01")


def test_categories():
    assert fs.aqi_category(50) == "Good"
    assert fs.aqi_category(201) == "Poor"
    assert fs.aqi_category(450) == "Severe"


def test_html_states_limits(report):
    html = fs.trust_html(report)
    assert "Cities it has never seen" in html and "Not live" in html
    assert report["test_end"] in html
    assert fs.hero_html(report).count("12.8%") == 1


def test_per_city_counts(report):
    beating = sum(1 for r in report["per_city"] if r["model_mae"] < r["persistence_mae"])
    assert beating == report["cities_beating_persistence"]
