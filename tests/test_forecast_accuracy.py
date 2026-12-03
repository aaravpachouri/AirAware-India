import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import forecast_accuracy as fa
import station_modelled as sm


def test_region_confidence_flags_lower_region():
    report = {"within_region": [
        {"mean_lat": 28.0, "mean_lon": 77.0, "stations": 10, "improvement_pct": 9.0, "confidence": "standard"},
        {"mean_lat": 17.0, "mean_lon": 78.0, "stations": 10, "improvement_pct": -50.0, "confidence": "lower"}]}
    assert sm.region_confidence(28.5, 77.1, report)["level"] == "standard"
    assert sm.region_confidence(17.4, 78.5, report)["level"] == "lower"
    assert sm.region_confidence(1, 1, {})["level"] == "unknown"


def test_score_with_no_ledger(tmp_path):
    out = fa.score(history_path=tmp_path / "none.gz", ledger=tmp_path / "l.jsonl", report=tmp_path / "r.json",
                   now=datetime(2026, 12, 3, tzinfo=timezone.utc))
    assert out["scored"] == 0 and (tmp_path / "r.json").exists()


def test_score_counts_only_scored_live_rows(tmp_path):
    rows = [{"station_id": 1, "issued_at": "2026-12-01T00:00:00Z", "target_at": "2026-12-02T00:00:00Z",
             "predicted": 100, "persistence": 160, "live": True, "actual": 110},
            {"station_id": 2, "issued_at": "2026-12-01T00:00:00Z", "target_at": "2026-12-02T00:00:00Z",
             "predicted": 100, "persistence": 160, "live": False, "actual": 110},
            {"station_id": 3, "issued_at": "2026-12-01T00:00:00Z", "target_at": "2026-12-02T00:00:00Z",
             "predicted": 100, "persistence": 160, "live": True, "actual": None}]
    (tmp_path / "l.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = fa.score(history_path=tmp_path / "none.gz", ledger=tmp_path / "l.jsonl", report=tmp_path / "r.json",
                   now=datetime(2026, 12, 3, tzinfo=timezone.utc))
    assert out["scored"] == 1 and out["pending"] == 1 and out["model_mae"] == 10.0
