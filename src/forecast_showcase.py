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
.fc-hero {position: relative; overflow: hidden; padding: 34px 36px 30px; border-radius: 28px;
  border: 1px solid rgba(85,226,176,.30);
  background: radial-gradient(900px 340px at 0% 0%, rgba(85,226,176,.20), transparent 62%),
              radial-gradient(700px 320px at 100% 100%, rgba(96,165,250,.16), transparent 60%),
              linear-gradient(160deg, rgba(14,24,34,.96), rgba(9,14,22,.96));
  box-shadow: 0 24px 60px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.06);}
.fc-kicker {display:inline-block; padding: 5px 14px; border-radius: 999px; font-size: .72rem; letter-spacing: .16em;
  text-transform: uppercase; color: #55e2b0; font-weight: 700; background: rgba(85,226,176,.10); border: 1px solid rgba(85,226,176,.28);}
.fc-big {font-size: 3.4rem; font-weight: 800; line-height: 1.04; letter-spacing: -.02em; margin: 16px 0 10px;
  background: linear-gradient(95deg, #ffffff 10%, #9ff3d6 55%, #8cc4ff 100%); -webkit-background-clip: text; background-clip: text; color: transparent;}
.fc-sub {color: #a9b6c5; font-size: 1.04rem; line-height: 1.6; max-width: 58rem;}
.fc-grid {display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 16px; margin-top: 24px;}
.fc-tile {padding: 18px 20px; border-radius: 18px; background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.09);
  backdrop-filter: blur(6px); transition: transform .2s ease, border-color .2s ease;}
.fc-tile:hover {transform: translateY(-3px); border-color: rgba(85,226,176,.45);}
.fc-tile b {display:block; font-size: 1.8rem; font-weight: 750; color:#f4f7fb; letter-spacing: -.01em;}
.fc-tile span {color:#8e9db0; font-size:.86rem;}
.fc-trust {display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap: 16px; margin: 20px 0 10px;}
.fc-card {padding: 18px 20px; border-radius: 18px; border: 1px solid rgba(255,255,255,.08); background: rgba(255,255,255,.03);
  color:#bcc7d4; font-size:.92rem; line-height: 1.55; transition: transform .2s ease;}
.fc-card:hover {transform: translateY(-3px);}
.fc-card h4 {margin: 10px 0 6px; font-size: 1.04rem; color:#f4f7fb;}
.fc-yes {border-color: rgba(85,226,176,.38); background: linear-gradient(180deg, rgba(85,226,176,.07), rgba(255,255,255,.02));}
.fc-no {border-color: rgba(255,170,90,.38); background: linear-gradient(180deg, rgba(255,170,90,.07), rgba(255,255,255,.02));}
.fc-off {border-color: rgba(120,140,165,.35);}
.fc-pill {display:inline-block; padding: 3px 11px; border-radius: 999px; font-size:.74rem; font-weight:700; letter-spacing:.04em;}
.fc-pill-g {background: rgba(85,226,176,.16); color:#55e2b0;} .fc-pill-o {background: rgba(255,170,90,.16); color:#ffaa5a;} .fc-pill-s {background: rgba(120,140,165,.20); color:#a9b6c5;}
.fc-h {font-size: 1.45rem; font-weight: 750; color:#f4f7fb; margin: 34px 0 4px; letter-spacing:-.01em;}
.fc-hsub {color:#8e9db0; font-size:.92rem; margin-bottom: 14px;}
.fc-res {display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 14px; margin: 14px 0;}
.fc-r {padding: 18px 18px 16px; border-radius: 18px; background: rgba(255,255,255,.035); border: 1px solid rgba(255,255,255,.08); border-top: 3px solid var(--c);}
.fc-r small {display:block; color:#8e9db0; font-size:.78rem; letter-spacing:.06em; text-transform:uppercase;}
.fc-r b {display:block; font-size: 2.4rem; font-weight: 800; color:#f4f7fb; line-height:1.15; margin: 4px 0;}
.fc-r em {font-style: normal; font-size:.84rem; font-weight:650; color: var(--c);}
.fc-r-star {background: linear-gradient(180deg, rgba(85,226,176,.12), rgba(255,255,255,.03)); box-shadow: 0 0 0 1px rgba(85,226,176,.35), 0 12px 30px rgba(85,226,176,.10);}
.fc-verdict {padding: 14px 18px; border-radius: 14px; font-size:.95rem; color:#d6dee8; border: 1px solid rgba(96,165,250,.30); background: rgba(96,165,250,.08);}
.fc-chartwrap {padding: 18px 14px 6px; border-radius: 20px; border: 1px solid rgba(255,255,255,.08); background: rgba(10,16,24,.7); margin: 10px 0;}
@media (max-width: 800px) {.fc-grid, .fc-trust, .fc-res {grid-template-columns: 1fr;} .fc-big {font-size: 2.3rem;} .fc-hero {padding: 24px 20px;}}
</style>
"""


AQI_COLORS = {"Good": "#55e2b0", "Satisfactory": "#a3e635", "Moderate": "#facc15",
              "Poor": "#fb923c", "Very Poor": "#f87171", "Severe": "#c084fc"}


def result_html(ex: dict) -> str:
    def tile(label, value, note, cat, star=False):
        color = AQI_COLORS.get(cat, "#9daab8")
        cls = "fc-r fc-r-star" if star else "fc-r"
        return (f'<div class="{cls}" style="--c:{color}"><small>{escape(label)}</small>'
                f'<b>{value:.0f}</b><em>{escape(note)}</em></div>')
    return ('<div class="fc-res">'
            + tile("AQI on that day", ex["today"], aqi_category(ex["today"]), aqi_category(ex["today"]))
            + tile("AirAware forecast", ex["forecast"], aqi_category(ex["forecast"]), aqi_category(ex["forecast"]), star=True)
            + tile("What actually happened", ex["actual"], aqi_category(ex["actual"]), aqi_category(ex["actual"]))
            + tile('"Tomorrow = today" guess', ex["today"], f"off by {ex['baseline_error']:.0f}", "")
            + '</div>')


def forecast_chart(city_rows: pd.DataFrame):
    import altair as alt

    df = city_rows.tail(120)[["Date", "Actual_next_day", "Predicted_next_day", "AQI_today"]].rename(columns={
        "Actual_next_day": "Actual next day", "Predicted_next_day": "AirAware forecast",
        "AQI_today": "Today's AQI (baseline)"})
    long = df.melt("Date", var_name="Series", value_name="AQI")
    order = ["Actual next day", "AirAware forecast", "Today's AQI (baseline)"]
    scale = alt.Scale(domain=order, range=["#f4f7fb", "#55e2b0", "#fb923c"])
    base = alt.Chart(long).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(labelColor="#8e9db0", grid=False, domain=False, tickColor="#2a3441")),
        y=alt.Y("AQI:Q", title="AQI", axis=alt.Axis(labelColor="#8e9db0", titleColor="#8e9db0", gridColor="#1d2733", domain=False)),
        color=alt.Color("Series:N", scale=scale, legend=alt.Legend(orient="top", title=None, labelColor="#c3ccd7", symbolType="stroke")),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=order, range=[[1, 0], [1, 0], [4, 4]]), legend=None),
        strokeWidth=alt.StrokeWidth("Series:N", scale=alt.Scale(domain=order, range=[1.8, 3.2, 1.6]), legend=None),
        opacity=alt.Opacity("Series:N", scale=alt.Scale(domain=order, range=[0.75, 1, 0.8]), legend=None),
    )
    return (base.mark_line(interpolate="monotone").properties(height=320, background="transparent")
            .configure_view(strokeWidth=0))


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

    st.markdown('<div class="fc-h">Try it on a held-out day</div><div class="fc-hsub">Only dates the model never '
                'trained on are listed, so every forecast below is a real out-of-sample test.</div>', unsafe_allow_html=True)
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
    st.markdown(result_html(ex), unsafe_allow_html=True)
    verdict = {"model": "The forecast was closer than repeating today's AQI.",
               "baseline": "Repeating today's AQI was closer on this day. The model wins on average, not every day.",
               "tie": "Both were equally close."}[ex["closer"]]
    st.markdown(f'<div class="fc-verdict">Forecast missed by <b>{ex["model_error"]:.0f}</b> AQI points; the baseline missed by '
                f'<b>{ex["baseline_error"]:.0f}</b>. {escape(verdict)}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="fc-h">{escape(city)}: forecast vs reality</div><div class="fc-hsub">Last 120 held-out days.</div>',
                unsafe_allow_html=True)
    st.altair_chart(forecast_chart(city_rows), use_container_width=True)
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
