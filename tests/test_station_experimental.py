"""Experimental small-edge station forecast: labeled, gated, and schema-checked."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import station_forecast as sf
import station_experimental as se


def test_published_experimental_report_is_honest():
    report = json.loads(se.EXP_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["status"] == "experimental_small_edge"
    for key in ("temporal_holdout", "station_holdout"):
        gain = report[key]["improvement_over_best_baseline_pct"]
        assert 0 < gain < report["minimum_required_improvement_pct"]
    assert "Not an official CPCB forecast" in report["note"]
    # The strict gated report must stay closed.
    gated = json.loads(sf.REPORT_PATH.read_text(encoding="utf-8"))
    assert gated["forecast_enabled"] is False


def test_artifact_matches_schema_and_shrinks_toward_persistence():
    artifact = joblib.load(se.EXP_MODEL_PATH)
    assert artifact["features"] == list(se.EXP_FEATURES)
    assert artifact["validation_status"] == "experimental_small_edge"
    assert artifact["shrink"] == 0.5


def test_no_experimental_files_means_no_forecast(tmp_path):
    result = sf.predict_station_forecast(
        1, history_path=tmp_path / "none.jsonl.gz",
        model_path=tmp_path / "m.joblib", report_path=tmp_path / "r.json")
    assert result["available"] is False


def test_prediction_is_labeled_experimental_on_real_history():
    result = sf.predict_station_forecast(
        5608, issued_at=datetime(2026, 11, 16, 18, tzinfo=timezone.utc))
    assert result["available"] is True
    assert result["experimental"] is True
    assert "less than the 5% bar" in result["validation"]
    assert abs(result["predicted_aqi"] - result["current_aqi"]) < 0.5 * 200
