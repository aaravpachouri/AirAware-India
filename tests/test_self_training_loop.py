import gzip
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import self_training_loop as loop  # noqa: E402
import weather_inputs as wi  # noqa: E402

NOW = datetime(2026, 12, 10, 4, 0, tzinfo=timezone.utc)


def _models(path, horizons):
    path.write_text(json.dumps({"schema_version": 1, "models": {str(h): {"horizon_days": h, "m": 1} for h in horizons}}))


def test_failed_gate_keeps_previous_model_for_grace_period_then_retires(tmp_path):
    p = tmp_path / "m.json"
    _models(p, [2])
    old = p.read_text()
    rec = {"2": {"first_published": "2026-12-01T00:00:00Z", "last_passed": "2026-12-08T04:00:00Z"}}
    p.unlink()  # trainer found nothing passing and removed the file
    out = loop.retain_previous_models(p, old, rec, NOW)
    assert out["kept"] == [2]
    kept = json.loads(p.read_text())["models"]["2"]
    assert kept["retained_after_failed_retrain"] is True
    # a week and a day later it is retired, not kept forever
    p.unlink()
    out = loop.retain_previous_models(p, old, rec, NOW + timedelta(days=9))
    assert out["retired"] == [2] and not p.exists()


def test_passing_retrain_replaces_old_model_and_records_pass(tmp_path):
    p = tmp_path / "m.json"
    _models(p, [2, 3])
    old = p.read_text()
    _models(p, [2])
    rec = {}
    out = loop.retain_previous_models(p, old, rec, NOW)
    assert out["passed"] == [2]
    assert rec["2"]["last_passed"].startswith("2026-12-10")


def test_one_failing_step_does_not_stop_the_rest_and_is_reported(tmp_path):
    calls = []

    def ok(ctx):
        calls.append("ok")
        return {"status": "ok"}

    def boom(ctx):
        raise RuntimeError("network down")

    status = loop.run_loop((("a", boom), ("b", ok)), now=NOW, status_path=tmp_path / "s.json",
                           badge_path=tmp_path / "b.json")
    assert calls == ["ok"]
    assert status["overall"] == "degraded" and status["failed_steps"] == ["a"]
    assert status["last_success_at"] is None
    assert "needs attention" in json.loads((tmp_path / "b.json").read_text())["message"]


def test_recent_healthy_run_is_skipped_unless_forced(tmp_path):
    sp, bp = tmp_path / "s.json", tmp_path / "b.json"
    loop.run_loop((("a", lambda c: {"status": "ok"}),), now=NOW, status_path=sp, badge_path=bp)
    again = loop.run_loop((("a", lambda c: {"status": "ok"}),), now=NOW + timedelta(hours=3),
                          status_path=sp, badge_path=bp)
    assert again["skipped"] is True
    forced = loop.run_loop((("a", lambda c: {"status": "ok"}),), now=NOW + timedelta(hours=3), force=True,
                           status_path=sp, badge_path=bp)
    assert forced["overall"] == "healthy"


def test_degraded_run_is_retried_by_the_next_trigger(tmp_path):
    sp, bp = tmp_path / "s.json", tmp_path / "b.json"
    loop.run_loop((("a", lambda c: 1 / 0),), now=NOW, status_path=sp, badge_path=bp)
    again = loop.run_loop((("a", lambda c: {"status": "ok"}),), now=NOW + timedelta(minutes=30),
                          status_path=sp, badge_path=bp)
    assert again["overall"] == "healthy"


def test_weather_cache_tops_up_incrementally_and_stops_cleanly_on_rate_limit(tmp_path, monkeypatch):
    om = tmp_path / "om.json.gz"
    stations = {str(i): {"lat": 28.5 + i, "lon": 77.0} for i in range(3)}
    with gzip.open(om, "wt") as f:
        json.dump({"time": ["2026-12-01T00:00"], "stations": stations}, f)
    store_path = tmp_path / "w.json.gz"
    today = date(2026, 12, 6)  # complete days through Dec 4 -> 4 days from Dec 1

    def fake(url, params):
        s, e = date.fromisoformat(params["start_date"]), date.fromisoformat(params["end_date"])
        hours = ((e - s).days + 1) * 24
        n = len(params["latitude"].split(","))
        block = {col: [1.0] * hours for col in params["hourly"].split(",")}
        return [{"hourly": {"time": ["x"] * (hours - 1) + ["end"], **block}} for _ in range(n)]

    res = wi.update_store(store_path, today=today, om_path=om, pause=0, fetch=fake)
    assert res["coverage"] == 1.0 and not res["rate_limited"]
    store = wi.load_store(store_path)
    assert len(next(iter(store["cells"].values()))["temperature_2m"]) == 4 * 8
    # two days later only the new days are fetched and appended, not re-downloaded
    seen = []

    def spy(url, params):
        seen.append(params["start_date"])
        return fake(url, params)

    wi.update_store(store_path, today=date(2026, 12, 8), om_path=om, pause=0, fetch=spy)
    assert set(seen) == {"2026-12-05"}
    store = wi.load_store(store_path)
    assert len(next(iter(store["cells"].values()))["temperature_2m"]) == 6 * 8

    # rate limit mid-run: progress is kept, no exception, reported as not rate-failed coverage
    def limited(url, params):
        raise wi.RateLimited("Open-Meteo rate limit: hourly")

    res = wi.update_store(tmp_path / "w2.json.gz", today=today, om_path=om, pause=0, fetch=limited)
    assert res["rate_limited"] is True and res["coverage"] == 0.0


def test_live_weather_row_uses_the_block_ending_at_issue_time():
    import pandas as pd
    n = 8 * 6
    cols = {}
    for ld in wi.LEADS:
        for v in wi.VARS:
            cols[wi._col(v, ld)] = [float(i) for i in range(n)]
        cols[wi._col("wind_u", ld)] = [1.0] * n
        cols[wi._col("wind_v", ld)] = [0.0] * n
    t0 = pd.Timestamp("2026-12-01T00:00:00Z")
    row = wi.live_weather_row(cols, t0, 1, pd.Timestamp("2026-12-02T12:00:00Z"))
    assert row is not None and row["w_u"] == 1.0
    # an issue time whose target day is beyond the forecast has no row, rather than a guess
    assert wi.live_weather_row(cols, t0, 4, pd.Timestamp("2026-12-05T12:00:00Z")) is None


def test_network_error_keeps_progress_and_is_not_a_failure(tmp_path):
    import requests
    om = tmp_path / "om.json.gz"
    with gzip.open(om, "wt") as f:
        json.dump({"time": ["2026-12-01T00:00"], "stations": {"1": {"lat": 28.5, "lon": 77.0}}}, f)

    def boom(url, params):
        raise requests.ReadTimeout("slow")

    res = wi.update_store(tmp_path / "w.json.gz", today=date(2026, 12, 6), om_path=om, pause=0, fetch=boom)
    assert res["interrupted"] is True and res["coverage"] == 0.0
