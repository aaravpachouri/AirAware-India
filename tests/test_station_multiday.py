"""Multi-day experimental horizons: only gated horizons are published, labeled honestly."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import station_multiday as sm
import station_experimental as se


def test_report_publishes_only_horizons_that_beat_baselines():
    report = json.loads(sm.MULTI_REPORT_PATH.read_text(encoding="utf-8"))
    published = set()
    for key, h in report["horizons"].items():
        t = h["temporal_holdout"]["improvement_over_best_baseline_pct"]
        s = h["station_holdout"]["improvement_over_best_baseline_pct"]
        assert h["forecast_enabled"] == (t > 0 and s > 0)
        if h["forecast_enabled"]:
            published.add(int(key))
    assert published == set(report["validated_or_experimental_horizons"])
    assert "Not an official CPCB forecast" in report["note"]


def test_artifact_matches_published_horizons():
    artifact = sm.load_multiday()
    report = json.loads(sm.MULTI_REPORT_PATH.read_text(encoding="utf-8"))
    assert {int(k) for k in artifact["models"]} == set(report["validated_or_experimental_horizons"])
    for entry in artifact["models"].values():
        assert entry["anchor"] in sm.ANCHORS and entry["shrink"] == 0.5
        assert entry["residual_p90"] > 0


def test_prediction_stays_near_anchor():
    artifact = sm.load_multiday()
    entry = next(iter(artifact["models"].values()))
    f = {"aqi_current": 150.0, "aqi_lag_24h": 140.0, "aqi_lag_48h": 130.0, "aqi_3day_mean": 140.0,
         "hour_sin": 0.0, "hour_cos": 1.0, "weekday_sin": 0.0, "weekday_cos": 1.0}
    for p in se.POLLUTANTS:
        f[p] = 40.0
        f[f"{p}_change_24h"] = 0.0
    value = sm.predict_multiday(entry, f)
    assert abs(value - f[entry["anchor"]]) < 80


def test_unreadable_artifact_means_no_models(tmp_path):
    assert sm.load_multiday(tmp_path / "missing.json") == {"models": {}}
