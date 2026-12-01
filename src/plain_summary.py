"""Plain-language air quality summary: what it means, who should care, how far to trust it.

Pure functions, no network. Used by the dashboard and by a small offline CLI:

    python src/plain_summary.py --aqi 180 --age 3 --subindex pm25=180 --subindex no2=60
    python src/plain_summary.py --aqi 180 --age 40 --basis snapshot
    python src/plain_summary.py --error no_stations

This is an estimate from OpenAQ data, not an official CPCB reading.
"""
from __future__ import annotations

import argparse
import math
from typing import Any

BANDS = [
    (50, "Good", "Air pollution is low. Normal outdoor activity is fine.", None),
    (100, "Satisfactory", "Air is acceptable for most people.",
     "Very sensitive people may notice mild breathing discomfort."),
    (200, "Moderate", "Air may feel uncomfortable for some people. "
     "Consider shorter outdoor activity if you notice discomfort.",
     "People with asthma, heart or lung conditions, children and older adults should take it easier outdoors."),
    (300, "Poor", "Pollution is high. Cut back on long outdoor activity.",
     "People with asthma, heart or lung conditions, children and older adults should stay indoors where possible."),
    (400, "Very Poor", "Pollution is very high. Limit time outdoors.",
     "Sensitive groups should avoid going out. Everyone else should avoid hard exercise outside."),
    (math.inf, "Severe", "Pollution is extremely high. Avoid time outdoors.",
     "Keep windows closed. Everyone, especially sensitive groups, should avoid outdoor exertion."),
]

POLLUTANT_NAMES = {
    "pm25": "fine dust (PM2.5)", "pm10": "coarse dust (PM10)", "no2": "nitrogen dioxide (NO2)",
    "so2": "sulphur dioxide (SO2)", "co": "carbon monoxide (CO)", "o3": "ozone (O3)",
}

ERRORS = {
    "no_stations": "No monitoring station is available right now. Try again later or pick another city.",
    "no_data": "The station did not return any readings. This is usually temporary on the data provider's side.",
    "api_key_missing": "Live data is switched off because no OpenAQ API key is set. Add OPENAQ_API_KEY to turn it on.",
    "rate_limited": "The data provider is limiting requests right now. Wait a minute and try again.",
    "stale": "The newest reading is more than a day old, so it does not show current air quality.",
    "insufficient_coverage": "Not enough hourly readings in the last 24 hours to calculate a reliable AQI.",
    "model_missing": "The forecast model could not be loaded, so only the current estimate is shown.",
}


def band_for(aqi: float | None) -> tuple[str, str, str | None]:
    """Return (category, advice, sensitive-group note). Unavailable for None or NaN."""
    if aqi is None or not isinstance(aqi, (int, float)) or math.isnan(aqi):
        return "Unavailable", "No AQI estimate could be calculated.", None
    aqi = max(0.0, float(aqi))
    for limit, name, advice, note in BANDS:
        if aqi <= limit:
            return name, advice, note
    return BANDS[-1][1], BANDS[-1][2], BANDS[-1][3]


def main_pollutant(subindices: dict[str, Any] | None) -> str | None:
    """Pollutant with the highest finite sub-index, as a plain name."""
    best, best_v = None, -1.0
    for key, value in (subindices or {}).items():
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and v > best_v:
            best, best_v = key, v
    return POLLUTANT_NAMES.get(str(best).lower(), str(best).upper()) if best is not None else None


def trust_level(age_hours: float | None, basis: str = "hourly") -> tuple[str, str]:
    """How far to trust the current estimate. Returns (level, one-line explanation)."""
    if age_hours is None or not isinstance(age_hours, (int, float)) or math.isnan(age_hours):
        return "low", "Trust: low. We could not tell how old the reading is."
    age = float(age_hours)
    if age < 0:
        return "low", "Trust: low. The reading's timestamp is in the future, so its age is unclear."
    if age > 24:
        return "low", (f"Trust: low. The latest reading is about {_age_text(age)} old. "
                       "Treat it as history, not current air.")
    if basis == "snapshot":
        return "medium", (f"Trust: medium. This comes from the single latest reading "
                          f"({_age_text(age)} old), not a full 24-hour average.")
    if age > 6:
        return "medium", (f"Trust: medium. Based on hourly averages, but the newest data is "
                          f"{_age_text(age)} old.")
    return "high", ("Trust: fairly high for an estimate. Based on 24-hour averages with enough hourly readings. "
                    "It is still not an official CPCB figure.")


def _age_text(age: float) -> str:
    if age < 1:
        m = max(1, round(age * 60))
        return f"{m} minute" + ("" if m == 1 else "s")
    if age < 48:
        h = round(age)
        return f"{h} hour" + ("" if h == 1 else "s")
    d = round(age / 24)
    return f"{d} days"


def outlook_line(aqi: float | None, tomorrow: float | None) -> str | None:
    if aqi is None or tomorrow is None:
        return None
    try:
        a, t = float(aqi), float(tomorrow)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(a) and math.isfinite(t)):
        return None
    cat = band_for(t)[0]
    d = t - a
    if abs(d) <= 5:
        move = f"about the same ({t:.0f})"
    elif d < 0:
        move = f"better ({a:.0f} to {t:.0f})"
    else:
        move = f"worse ({a:.0f} to {t:.0f})"
    return f"Tomorrow looks {move}, category {cat}. Forecasts are less certain than today's reading."


def summarize_air(aqi: float | None, *, age_hours: float | None = None,
                  subindices: dict[str, Any] | None = None, tomorrow: float | None = None,
                  basis: str = "hourly") -> dict[str, Any]:
    category, advice, note = band_for(aqi)
    available = category != "Unavailable"
    pollutant = main_pollutant(subindices) if available else None
    level, trust = trust_level(age_hours, basis) if available else ("none", "Trust: none. There is no estimate to trust.")
    headline = (f"Air quality is {category} (AQI about {float(aqi):.0f})." if available
                else "Air quality could not be estimated.")
    parts = [headline, advice]
    if note:
        parts.append(note)
    if pollutant:
        parts.append(f"Main driver: {pollutant}.")
    parts.append(trust)
    out = outlook_line(aqi, tomorrow) if available else None
    if out:
        parts.append(out)
    return {"category": category, "headline": headline, "advice": advice,
            "sensitive_note": note, "main_pollutant": pollutant,
            "trust_level": level, "trust_line": trust, "outlook_line": out,
            "text": "\n".join(parts)}


def explain_error(kind: str) -> str:
    return ERRORS.get(kind, "Something went wrong while loading air quality data. Try again in a few minutes.")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Plain-language AQI summary (offline).")
    p.add_argument("--aqi", type=float)
    p.add_argument("--age", type=float, help="age of newest reading, hours")
    p.add_argument("--tomorrow", type=float)
    p.add_argument("--basis", choices=["hourly", "snapshot"], default="hourly")
    p.add_argument("--subindex", action="append", default=[], metavar="POLLUTANT=VALUE")
    p.add_argument("--error", choices=sorted(ERRORS))
    a = p.parse_args(argv)
    if a.error:
        print(explain_error(a.error))
        return 0
    sub = {}
    for item in a.subindex:
        k, _, v = item.partition("=")
        try:
            sub[k.strip().lower()] = float(v)
        except ValueError:
            p.error(f"bad --subindex value: {item}")
    print(summarize_air(a.aqi, age_hours=a.age, subindices=sub, tomorrow=a.tomorrow, basis=a.basis)["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
