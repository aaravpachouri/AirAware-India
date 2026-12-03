"""Self-training loop: one idempotent entry point that keeps AirAware's models current.

Run daily (and on every fresh data ingest) by .github/workflows/self-training-loop.yml.
Each step is isolated: one failing step never blocks the others, every failure is recorded in
reports/loop_status.json, and the workflow opens a GitHub issue when anything failed.

Steps
  1. modelled_inputs   pull free Open-Meteo/CAMS history, retrain the modelled-input fallback (gated)
  2. live_ledger       log fresh live forecasts, score matured ones against later sensor readings
  3. station_multiday  retrain 2-3 day station models (gated per horizon)
  4. weather_inputs    top up the weather-forecast cache within a per-run request budget
  5. weather_multiday  retrain weather-aware 1-4 day models once the cache is complete (gated)
  6. ingestion_health  flag stale sensor ingestion so a silent outage becomes visible

Gates: a model is published only if it beats the baselines on the chronological AND unseen-station
holdouts (the trainers enforce that). If a retrain fails a gate for a horizon that was published
before, the previous entry stays live for a short grace period and is then retired.
Nothing here relaxes a gate or claims validation that the reports do not show.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

STATUS_PATH = ROOT / "reports" / "loop_status.json"
BADGE_PATH = ROOT / "reports" / "loop_badge.json"
CURSOR_PATH = ROOT / "data" / "station_hourly_history_cursor.json"
GRACE_DAYS = 7
INGEST_STALE_HOURS = 36
MIN_WEATHER_COVERAGE = 0.95


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse(ts: str | None):
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


# ---------------------------------------------------------------- gated retention

def retain_previous_models(model_path: Path, old_text: str | None, record: dict, now: datetime,
                           grace_days: int = GRACE_DAYS) -> dict:
    """Keep last good horizons live for a short grace period when a retrain no longer passes its gate.

    `record` maps horizon -> {"first_published", "last_passed"} and is updated in place.
    Returns {"kept": [...], "retired": [...], "passed": [...]}.
    """
    model_path = Path(model_path)
    new = {}
    if model_path.exists():
        try:
            new = json.loads(model_path.read_text(encoding="utf-8")).get("models", {})
        except ValueError:
            new = {}
    old = {}
    if old_text:
        try:
            old = json.loads(old_text).get("models", {})
        except ValueError:
            old = {}
    out = {"passed": sorted(int(k) for k in new), "kept": [], "retired": []}
    for h in new:
        rec = record.setdefault(str(h), {})
        rec.setdefault("first_published", _iso(now))
        rec["last_passed"] = _iso(now)
        rec.pop("retained_since", None)
    merged = dict(new)
    for h, entry in old.items():
        if h in new:
            continue
        rec = record.setdefault(str(h), {})
        last = _parse(rec.get("last_passed")) or now
        if now - last <= timedelta(days=grace_days):
            entry = dict(entry)
            entry["retained_after_failed_retrain"] = True
            entry["retained_until"] = _iso(last + timedelta(days=grace_days))
            merged[h] = entry
            rec["retained_since"] = rec.get("retained_since") or _iso(now)
            out["kept"].append(int(h))
        else:
            out["retired"].append(int(h))
            rec["retired_at"] = _iso(now)
    if merged:
        payload = {"schema_version": 1, "models": merged}
        if old_text:
            try:
                payload.update({k: v for k, v in json.loads(old_text).items() if k not in payload})
            except ValueError:
                pass
        model_path.write_text(json.dumps(payload), encoding="utf-8")
    elif model_path.exists():
        model_path.unlink()
    return out


# ---------------------------------------------------------------- steps

def step_modelled_inputs(ctx) -> dict:
    import station_modelled as sm
    fetched = sm.update_open_meteo_history()
    report = sm.train_modelled()
    return {"status": "ok", "fetch": fetched if isinstance(fetched, dict) else {},
            "gate": {"status": report.get("status"), "forecast_enabled": bool(report.get("forecast_enabled")),
                     "temporal": (report.get("temporal_holdout") or {}).get("improvement_over_best_baseline_pct"),
                     "stations": (report.get("station_holdout") or {}).get("improvement_over_best_baseline_pct")}}


def step_live_ledger(ctx) -> dict:
    import forecast_accuracy as fa
    logged = fa.log_predictions(ctx["now"])
    scored = fa.score(now=ctx["now"])
    return {"status": "ok", "logged": logged, "pending": scored.get("pending"), "scored": scored.get("scored"),
            "improvement_vs_persistence_pct": scored.get("improvement_vs_persistence_pct")}


def _multiday_like(ctx, name, module, train_name, model_attr, report_attr, key):
    mod = __import__(module)
    model_path = getattr(mod, model_attr)
    old = model_path.read_text(encoding="utf-8") if model_path.exists() else None
    report = getattr(mod, train_name)()
    record = ctx["models"].setdefault(key, {})
    kept = retain_previous_models(model_path, old, record, ctx["now"])
    if kept["kept"]:
        rp = getattr(mod, report_attr)
        try:
            data = json.loads(rp.read_text(encoding="utf-8"))
            for h in kept["kept"]:
                data.setdefault("horizons", {}).setdefault(str(h), {})["retained_previous_model_until"] = \
                    record[str(h)].get("last_passed")
            data["published_horizons"] = sorted(set(data.get("published_horizons") or []) | set(kept["kept"]))
            rp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        except (OSError, ValueError):
            pass
    gates = {h: {"status": v.get("status"),
                 "temporal_pct": (v.get("temporal_holdout") or {}).get("improvement_over_best_baseline_pct"),
                 "station_pct": (v.get("station_holdout") or {}).get("improvement_over_best_baseline_pct")}
             for h, v in report.get("horizons", {}).items()}
    return {"status": "ok", "published": kept["passed"], "retained": kept["kept"], "retired": kept["retired"],
            "horizons": gates}


def step_station_multiday(ctx) -> dict:
    return _multiday_like(ctx, "station_multiday", "station_multiday", "train_multiday",
                          "MULTI_MODEL_PATH", "MULTI_REPORT_PATH", "multiday")


def step_weather_inputs(ctx) -> dict:
    import weather_inputs as wi
    budget = int(os.environ.get("WEATHER_CELL_DAY_BUDGET", "6000"))
    res = wi.update_store(cell_day_budget=budget, today=ctx["now"].date())
    res["status"] = "partial" if res.get("coverage", 0) < 1 else "ok"
    ctx["weather_coverage"] = res.get("coverage", 0)
    return res


def step_weather_multiday(ctx) -> dict:
    cov = ctx.get("weather_coverage")
    if cov is None or cov < MIN_WEATHER_COVERAGE:
        return {"status": "skipped", "reason": "weather cache still filling",
                "coverage": cov, "needs": MIN_WEATHER_COVERAGE}
    return _multiday_like(ctx, "station_weather_multiday", "station_weather_multiday", "train_weather_multiday",
                          "WX_MODEL_PATH", "WX_REPORT_PATH", "weather_multiday")


def step_ingestion_health(ctx) -> dict:
    try:
        cur = json.loads(CURSOR_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"status": "failed", "error": "sensor ingestion cursor missing or unreadable"}
    updated = _parse(cur.get("updated_at"))
    age_h = round((ctx["now"] - updated).total_seconds() / 3600, 1) if updated else None
    if age_h is None or age_h > INGEST_STALE_HOURS:
        return {"status": "failed", "sensor_ingest_age_hours": age_h,
                "error": f"sensor ingestion has not updated for more than {INGEST_STALE_HOURS} hours"}
    return {"status": "ok", "sensor_ingest_age_hours": age_h}


STEPS = (("modelled_inputs", step_modelled_inputs), ("live_ledger", step_live_ledger),
         ("station_multiday", step_station_multiday), ("weather_inputs", step_weather_inputs),
         ("weather_multiday", step_weather_multiday), ("ingestion_health", step_ingestion_health))


# ---------------------------------------------------------------- runner

def _load(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def run_loop(steps=STEPS, *, now: datetime | None = None, force: bool = False, min_hours: float = 16.0,
             status_path: Path = STATUS_PATH, badge_path: Path = BADGE_PATH, run_url: str | None = None) -> dict:
    now = now or datetime.now(timezone.utc)
    prev = _load(status_path)
    last_ok = _parse(prev.get("last_success_at"))
    # While the weather cache is still filling, every trigger runs (it resumes where the last one stopped).
    cache_complete = prev.get("weather_coverage", 1.0) >= 1.0
    if (not force and last_ok and now - last_ok < timedelta(hours=min_hours)
            and prev.get("overall") == "healthy" and cache_complete):
        return {"skipped": True, "reason": f"last successful run {_iso(last_ok)} is under {min_hours}h old"}
    ctx = {"now": now, "models": prev.get("models", {})}
    results = {}
    for name, fn in steps:
        t0 = time.time()
        try:
            res = fn(ctx) or {"status": "ok"}
        except Exception as exc:  # one broken step must not stop the rest
            res = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"[:300],
                   "trace": traceback.format_exc().splitlines()[-3:]}
        res["seconds"] = round(time.time() - t0, 1)
        res["finished_at"] = _iso(datetime.now(timezone.utc))
        old = (prev.get("steps") or {}).get(name, {})
        res["last_ok_at"] = res["finished_at"] if res["status"] in ("ok", "partial") else old.get("last_ok_at")
        results[name] = res
    failed = sorted(n for n, r in results.items() if r["status"] == "failed")
    overall = "healthy" if not failed else "degraded"
    status = {"schema_version": 1, "generated_at": _iso(now), "last_run_at": _iso(now), "overall": overall,
              "failed_steps": failed, "weather_coverage": ctx.get("weather_coverage", prev.get("weather_coverage", 1.0)),
              "last_success_at": _iso(now) if not failed else prev.get("last_success_at"),
              "steps": results, "models": ctx["models"], "run_url": run_url,
              "policy": ("Models publish only when they beat the baselines on the chronological and unseen-station "
                         "holdouts; a previously published horizon that stops passing is kept for "
                         f"{GRACE_DAYS} days, then retired. Research estimates, not official CPCB forecasts.")}
    Path(status_path).parent.mkdir(parents=True, exist_ok=True)
    Path(status_path).write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    badge = {"schemaVersion": 1, "label": "self-training loop",
             "message": (f"healthy · {now.strftime('%Y-%m-%d')}" if not failed else f"needs attention · {', '.join(failed)}"),
             "color": "brightgreen" if not failed else "orange"}
    Path(badge_path).write_text(json.dumps(badge) + "\n", encoding="utf-8")
    return status


if __name__ == "__main__":
    out = run_loop(force="--force" in sys.argv, run_url=os.environ.get("LOOP_RUN_URL"))
    print(json.dumps({k: out.get(k) for k in ("skipped", "reason", "overall", "failed_steps", "last_success_at")},
                     indent=2))
    sys.exit(1 if out.get("failed_steps") else 0)
