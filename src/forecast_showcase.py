"""Headline next-day forecast page: held-out evidence, honest scope, and a date explorer.

Everything shown here comes from reports/city_forecast_holdout.json and
data/city_forecast_holdout_predictions.csv (see export_city_forecast_showcase.py). Only dates the
model never trained on are offered, so every comparison is out-of-sample.
"""
from __future__ import annotations

import json
from functools import lru_cache
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "city_forecast_holdout.json"
PREDICTIONS_PATH = ROOT / "data" / "city_forecast_holdout_predictions.csv"


def aqi_category(aqi: float) -> str:
    for limit, label in ((50, "Good"), (100, "Satisfactory"), (200, "Moderate"),
                         (300, "Poor"), (400, "Very Poor")):
        if aqi <= limit:
            return label
    return "Severe"


@lru_cache(maxsize=1)
def load_report(path: str = str(REPORT_PATH)) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_predictions(path: str = str(PREDICTIONS_PATH)) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame.sort_values(["City", "Date"]).reset_index(drop=True)


def city_summary(report: dict, city: str) -> dict:
    for row in report["per_city"]:
        if row["city"] == city:
            return row
    raise KeyError(city)


def pick_example(predictions: pd.DataFrame, city: str, date) -> dict:
    """One held-out forecast with the 'tomorrow = today' guess beside it."""
    rows = predictions[(predictions["City"] == city) & (predictions["Date"] == pd.Timestamp(date))]
    if rows.empty:
        raise KeyError((city, str(date)))
    row = rows.iloc[0]
    model_err = abs(row["Predicted_next_day"] - row["Actual_next_day"])
    base_err = abs(row["AQI_today"] - row["Actual_next_day"])
    return {
        "today": float(row["AQI_today"]), "forecast": float(row["Predicted_next_day"]),
        "actual": float(row["Actual_next_day"]), "model_error": float(model_err),
        "baseline_error": float(base_err),
        "closer": ("model" if model_err < base_err else "baseline" if base_err < model_err else "tie"),
    }


def headline_stats(report: dict) -> dict:
    return {
        "improvement": f"{report['improvement_pct']:.1f}%",
        "model_mae": f"{report['model_mae']:.2f}",
        "persistence_mae": f"{report['persistence_mae']:.2f}",
        "r2": f"{report['r2']:.2f}",
        "cities": f"{report['cities_beating_persistence']} of {report['cities']}",
        "period": f"{report['test_start']} to {report['test_end']}",
        "rows": f"{report['test_rows']:,}",
    }


CSS = """
<style>
.fc-hero {padding: 26px 28px; border-radius: 22px; border: 1px solid rgba(85,226,176,.25);
  background: radial-gradient(1200px 300px at 0% 0%, rgba(85,226,176,.12), transparent 60%), rgba(13,20,29,.92);}
.fc-kicker {font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: #55e2b0; font-weight: 600;}
.fc-big {font-size: 3.1rem; font-weight: 700; line-height: 1.05; color: #f4f7fb; margin: 6px 0 4px;}
.fc-sub {color: #9daab8; font-size: 1.0rem; max-width: 62rem;}
.fc-grid {display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 14px; margin-top: 18px;}
.fc-tile {padding: 16px 18px; border-radius: 16px; background: rgba(255,255,255,.03); border: 1px solid rgba(255,255,255,.07);}
.fc-tile b {display:block; font-size: 1.55rem; color:#f4f7fb;}
.fc-tile span {color:#8795a6; font-size:.86rem;}
.fc-trust {display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 14px; margin: 18px 0 8px;}
.fc-card {padding: 16px 18px; border-radius: 16px; border: 1px solid rgba(255,255,255,.07); background: rgba(255,255,255,.026); color:#c3ccd7; font-size:.92rem;}
.fc-card h4 {margin: 0 0 6px; font-size: 1rem; color:#f4f7fb;}
.fc-yes {border-color: rgba(85,226,176,.35);} .fc-no {border-color: rgba(255,170,90,.35);} .fc-off {border-color: rgba(120,140,165,.35);}
.fc-pill {display:inline-block; padding: 3px 10px; border-radius: 999px; font-size:.78rem; font-weight:600; margin-right:6px;}
.fc-pill-g {background: rgba(85,226,176,.14); color:#55e2b0;} .fc-pill-o {background: rgba(255,170,90,.14); color:#ffaa5a;} .fc-pill-s {background: rgba(120,140,165,.18); color:#9daab8;}
@media (max-width: 800px) {.fc-grid, .fc-trust {grid-template-columns: 1fr;} .fc-big {font-size: 2.3rem;}}
</style>
"""


def hero_html(report: dict) -> str:
    s = headline_stats(report)
    return f"""
<div class="fc-hero">
  <div class="fc-kicker">Next-day AQI forecast &middot; city level</div>
  <div class="fc-big">{escape(s['improvement'])} lower error than &ldquo;tomorrow = today&rdquo;</div>
  <div class="fc-sub">A Random Forest trained on 2015&ndash;2020 CPCB city data and scored on later dates it never saw:
  {escape(s['rows'])} city-days from {escape(s['period'])}. Average miss {escape(s['model_mae'])} AQI points versus
  {escape(s['persistence_mae'])} for repeating today&rsquo;s AQI.</div>
  <div class="fc-grid">
    <div class="fc-tile"><b>{escape(s['model_mae'])} vs {escape(s['persistence_mae'])}</b><span>Mean error in AQI points, model vs baseline</span></div>
    <div class="fc-tile"><b>{escape(s['r2'])}</b><span>R&sup2; on the held-out period</span></div>
    <div class="fc-tile"><b>{escape(s['cities'])}</b><span>Cities where the model beat the baseline</span></div>
  </div>
</div>"""


def trust_html(report: dict) -> str:
    return f"""
<div class="fc-trust">
  <div class="fc-card fc-yes"><span class="fc-pill fc-pill-g">Shown</span><h4>Later dates, same cities</h4>
  Training stops {escape(report['last_training_feature_date'])}. The score above uses only dates from
  {escape(report['test_start'])} on, in the {report['cities']} cities the model was trained on.</div>
  <div class="fc-card fc-no"><span class="fc-pill fc-pill-o">Not shown</span><h4>Cities it has never seen</h4>
  On a city holdout the model did not beat the baseline, so treat it as a model for these
  {report['cities']} cities, not for any location.</div>
  <div class="fc-card fc-off"><span class="fc-pill fc-pill-s">Not live</span><h4>Historical dataset</h4>
  This data ends {escape(report['test_end'])} and the test window includes the 2020 lockdown.
  The live station forecast stays off until it passes its own validation.</div>
</div>"""


def render() -> None:
    import streamlit as st

    report = load_report()
    predictions = load_predictions()
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="aa-section-title"><h2>Next-Day Forecast</h2></div>', unsafe_allow_html=True)
    st.markdown('<div class="aa-section-subtitle">Tomorrow&rsquo;s AQI for 26 Indian cities, '
                'with the evidence next to it.</div>', unsafe_allow_html=True)
    st.markdown(hero_html(report), unsafe_allow_html=True)
    st.markdown(trust_html(report), unsafe_allow_html=True)

    st.markdown("### Try it on a held-out day")
    st.caption("Only dates the model never trained on are listed, so every forecast below is a real out-of-sample test.")
    cities = sorted(predictions["City"].unique())
    default_city = cities.index("Delhi") if "Delhi" in cities else 0
    c1, c2 = st.columns(2)
    with c1:
        city = st.selectbox("City", cities, index=default_city, key="fc_city")
    city_rows = predictions[predictions["City"] == city]
    dates = sorted(city_rows["Date"].dt.date.unique())
    with c2:
        date = st.selectbox("Forecast issued on", dates, index=len(dates) // 2, key=f"fc_date_{city}")
    ex = pick_example(predictions, city, date)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AQI on that day", f"{ex['today']:.0f}", aqi_category(ex["today"]), delta_color="off")
    m2.metric("AirAware forecast", f"{ex['forecast']:.0f}", aqi_category(ex["forecast"]), delta_color="off")
    m3.metric("What actually happened", f"{ex['actual']:.0f}", aqi_category(ex["actual"]), delta_color="off")
    m4.metric('"Tomorrow = today" guess',
              f"{ex['today']:.0f}", f"off by {ex['baseline_error']:.0f}", delta_color="off")
    verdict = {"model": "The forecast was closer than repeating today's AQI.",
               "baseline": "Repeating today's AQI was closer on this day. The model wins on average, not every day.",
               "tie": "Both were equally close."}[ex["closer"]]
    st.info(f"Forecast missed by **{ex['model_error']:.0f}** AQI points; the baseline missed by "
            f"**{ex['baseline_error']:.0f}**. {verdict}")

    st.markdown(f"### {city}: forecast vs reality over the held-out period")
    chart = city_rows.set_index("Date")[["Actual_next_day", "Predicted_next_day", "AQI_today"]].rename(columns={
        "Actual_next_day": "Actual next day", "Predicted_next_day": "AirAware forecast",
        "AQI_today": "Today's AQI (baseline)"})
    st.line_chart(chart.tail(120), height=320)
    cs = city_summary(report, city)
    gain = cs["improvement_pct"]
    if gain is not None and gain > 0:
        st.success(f"In {city} the model's average miss was {cs['model_mae']} vs {cs['persistence_mae']} for the baseline "
                   f"({gain:.1f}% lower) over {cs['rows']} held-out days.")
    else:
        st.warning(f"In {city} the model did not beat the baseline on held-out days ({cs['model_mae']} vs "
                   f"{cs['persistence_mae']}). It does better in some cities than others.")

    with st.expander("All 26 cities: held-out scorecard"):
        table = pd.DataFrame(report["per_city"]).rename(columns={
            "city": "City", "rows": "Held-out days", "model_mae": "Model error",
            "persistence_mae": "Baseline error", "improvement_pct": "Improvement %"})
        st.dataframe(table.sort_values("Improvement %", ascending=False), hide_index=True, use_container_width=True)
    st.caption("Research estimate built from the public CPCB city-day dataset (2015-2020). Method: "
               "chronological split, baseline comparison and limits are in the research report. "
               "Not an official CPCB forecast.")
