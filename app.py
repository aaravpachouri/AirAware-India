import sys

from pathlib import Path

from html import escape
import textwrap



import joblib

import pandas as pd

import time as _aa_t
_AA_T0 = _aa_t.perf_counter()
import streamlit as st

import streamlit.components.v1 as components





# ==========================================================

# PATHS

# ==========================================================



BASE_DIR = Path(__file__).resolve().parent

SRC_DIR = BASE_DIR / "src"



sys.path.insert(0, str(SRC_DIR))



from live_air import (

    get_available_locations,
    find_sensor_compatible_locations,

    get_live_air_quality,
    get_cpcb_averaged_air_quality,

    estimate_cpcb_style_aqi,

    get_aqi_category,

    get_freshness_label,

)

from live_forecast_features import build_live_forecast_features
from plain_summary import explain_error, summarize_air
import station_forecast as _station_forecast

predict_station_forecast = _station_forecast.predict_station_forecast

# Parse the nationwide station history once, in the background, so the first
# station request does not pay for it (later requests reuse the in-process index).
_warm = getattr(_station_forecast, "warm_history_cache", None)
if _warm is not None and not getattr(_station_forecast, "_warm_started", False):
    import threading as _threading
    _station_forecast._warm_started = True
    _threading.Thread(target=_warm, daemon=True).start()

import time as _time
from openaq_store import stored as _stored, FETCH_SECONDS as _FETCH_SECONDS, start_prefetch_once as _start_prefetch_once
calculate_station_aqi_movement = getattr(
    _station_forecast, "calculate_station_aqi_movement", None
)

if calculate_station_aqi_movement is None:
    # A Streamlit worker can retain an older imported module after a deploy.
    # Keep the dashboard bootable and make the unavailable calculation explicit.
    def calculate_station_aqi_movement(*args, **kwargs):
        return {
            "available": False,
            "reason": (
                "Station movement code is not loaded in this app worker yet. "
                "Restart the Streamlit app to load the latest deployment."
            ),
        }
from monthly_station_forecast import predict_remaining_month





# ==========================================================

# PAGE CONFIG

# ==========================================================



st.set_page_config(

    page_title="AirAware India",

    page_icon="🌍",

    layout="wide",

    initial_sidebar_state="expanded",

)





# ==========================================================

# PREMIUM GLOBAL CSS

# ==========================================================



st.markdown(

    """

<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');



:root {

    --aa-bg: #05080d;

    --aa-panel: rgba(13, 19, 27, 0.72);

    --aa-panel-strong: rgba(13, 20, 29, 0.92);

    --aa-border: rgba(255,255,255,0.075);

    --aa-text: #f4f7fb;

    --aa-muted: #8795a6;

    --aa-accent: #55e2b0;

    --aa-blue: #5aa8ff;

}



html, body, [class*="css"] {

    font-family: "Inter", sans-serif !important;

}



.stApp {

    background:

        radial-gradient(circle at 8% 8%, rgba(85,226,176,.065), transparent 24%),

        radial-gradient(circle at 94% 10%, rgba(90,168,255,.065), transparent 24%),

        linear-gradient(135deg, #05080d 0%, #07101a 52%, #04070b 100%);

    color: var(--aa-text);

}



.block-container {

    max-width: 1460px;

    padding-top: 2rem;

    padding-bottom: 5rem;

}



/* AirAware replacement for Streamlit Material Symbols sidebar icon */
[data-testid="stSidebarCollapseButton"] button [data-testid="stIconMaterial"] {
    font-size: 0 !important;
    line-height: 0 !important;
}
[data-testid="stSidebarCollapseButton"] button [data-testid="stIconMaterial"]::after {
    content: "»";
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    color: #8fa0b5;
    font-family: Arial, Helvetica, sans-serif !important;
    font-size: 25px !important;
    font-weight: 700;
    line-height: 1;
    transition: transform .22s ease, color .22s ease, text-shadow .22s ease;
}
[data-testid="stSidebarCollapseButton"] button:hover [data-testid="stIconMaterial"]::after {
    color: #ffffff;
    transform: translateX(3px);
    text-shadow: 0 0 9px rgba(85,226,176,.55), 0 0 18px rgba(85,226,176,.2);
}

[data-testid="stSidebar"] {

    background:

        linear-gradient(180deg, rgba(6,10,15,.97), rgba(4,8,12,.99)) !important;

    border-right: 1px solid rgba(255,255,255,.06);

}



[data-testid="stSidebar"] * {

    font-family: "Inter", sans-serif !important;

}



h1, h2, h3 {

    color: var(--aa-text) !important;

    letter-spacing: -.04em !important;

}



h1 {

    font-size: 2.55rem !important;

    font-weight: 800 !important;

}



h2 {

    font-size: 2rem !important;

    font-weight: 750 !important;

}



h3 {

    font-size: 1.22rem !important;

    font-weight: 700 !important;

}



p, label, .stCaption {

    color: var(--aa-muted) !important;

}



div[data-testid="stMetric"] {

    background:

        linear-gradient(145deg, rgba(17,26,36,.94), rgba(8,14,21,.9));

    border: 1px solid var(--aa-border);

    border-radius: 20px;

    padding: 21px;

    box-shadow:

        0 20px 60px rgba(0,0,0,.22),

        inset 0 1px 0 rgba(255,255,255,.025);

    transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;

}



div[data-testid="stMetric"]:hover {

    transform: translateY(-4px);

    border-color: rgba(85,226,176,.25);

    box-shadow:

        0 24px 68px rgba(0,0,0,.32),

        0 0 28px rgba(85,226,176,.05);

}



div[data-testid="stMetricLabel"] {

    color: #8e9cac !important;

    font-size: .82rem !important;

    font-weight: 600 !important;

}



div[data-testid="stMetricValue"] {

    color: #f2f6fa !important;

    font-size: 2.08rem !important;

    font-weight: 800 !important;

}



.stSelectbox > div > div,

.stMultiSelect > div > div,

.stTextInput > div > div {

    background: rgba(9,15,22,.88) !important;

    border-radius: 13px !important;

    border-color: rgba(255,255,255,.08) !important;

}



.stButton > button {

    border: 1px solid rgba(255,255,255,.08);

    border-radius: 12px;

    background: linear-gradient(135deg, rgba(24,35,47,.96), rgba(10,16,23,.96));

    color: #eff4f8;

    font-weight: 650;

    transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease;

}



.stButton > button:hover {

    transform: translateY(-2px);

    border-color: rgba(85,226,176,.28);

    box-shadow: 0 10px 28px rgba(0,0,0,.28);

}



div[data-testid="stAlert"] {

    border-radius: 16px;

    border: 1px solid rgba(255,255,255,.07);

    background: rgba(12,18,25,.72);

    backdrop-filter: blur(18px);

}



[data-testid="stDataFrame"] {

    border-radius: 16px;

    overflow: hidden;

    border: 1px solid rgba(255,255,255,.07);

}



hr {

    border-color: rgba(255,255,255,.06) !important;

}



[data-testid="stDecoration"] {

    display: none;

}



header {

    background: transparent !important;

}



::-webkit-scrollbar { width: 8px; }

::-webkit-scrollbar-track { background: #05080d; }

::-webkit-scrollbar-thumb {

    background: #1d2935;

    border-radius: 999px;

}

::-webkit-scrollbar-thumb:hover { background: #2c3e4f; }



/* =========================================================

   AIR AWARE // APP MOTION SYSTEM

   ========================================================= */



html {

    scroll-behavior: smooth;

}



body::before {

    content: "";

    position: fixed;

    top: 0;

    left: 0;

    width: 100%;

    height: 2px;

    z-index: 999999;

    pointer-events: none;

    transform-origin: left center;

    background: linear-gradient(90deg, #55e2b0, #5aa8ff, #a683ff);

    transform: scaleX(0);

    animation: aaScrollProgress linear both;

    animation-timeline: scroll(root block);

}



@keyframes aaScrollProgress {

    to { transform: scaleX(1); }

}



/* Smooth viewport entry for our custom section shells. */

.aa-reveal {

    opacity: 0;

    transform: translateY(24px) scale(.985);

    filter: blur(3px);

}



@supports (animation-timeline: view()) {

    .aa-reveal {

        animation: aaViewReveal linear both;

        animation-timeline: view();

        animation-range: entry 6% cover 30%;

    }

}



@keyframes aaViewReveal {

    to {

        opacity: 1;

        transform: translateY(0) scale(1);

        filter: blur(0);

    }

}



/* Sidebar entrance + motion-rich navigation. */

[data-testid="stSidebar"] {

    animation: aaSidebarEntrance .85s cubic-bezier(.16,1,.3,1) both;

}



@keyframes aaSidebarEntrance {

    from {

        opacity: 0;

        transform: translateX(-22px);

    }

    to {

        opacity: 1;

        transform: translateX(0);

    }

}



[data-testid="stSidebar"] div[role="radiogroup"] {

    gap: 3px;

}



[data-testid="stSidebar"] div[role="radiogroup"] label {

    position: relative;

    overflow: hidden;

    border-radius: 13px !important;

    padding: 8px 10px !important;

    margin: 2px 0 !important;

    transition:

        transform .24s cubic-bezier(.16,1,.3,1),

        background .24s ease,

        box-shadow .24s ease,

        color .24s ease;

}



[data-testid="stSidebar"] div[role="radiogroup"] label::after {

    content: "";

    position: absolute;

    inset: 0 auto 0 -100%;

    width: 100%;

    background: linear-gradient(

        90deg,

        transparent,

        rgba(85,226,176,.08),

        transparent

    );

    transition: left .5s ease;

    pointer-events: none;

}



[data-testid="stSidebar"] div[role="radiogroup"] label:hover {

    transform: translateX(6px);

    background: rgba(85,226,176,.05) !important;

    box-shadow:

        inset 2px 0 0 rgba(85,226,176,.45),

        0 8px 24px rgba(0,0,0,.12);

}



[data-testid="stSidebar"] div[role="radiogroup"] label:hover::after {

    left: 100%;

}



[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {

    background:

        linear-gradient(

            90deg,

            rgba(85,226,176,.105),

            rgba(85,226,176,.018)

        ) !important;

    box-shadow:

        inset 2px 0 0 rgba(85,226,176,.9),

        0 8px 28px rgba(0,0,0,.14);

}



[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {

    animation: aaBrandEntrance 1s cubic-bezier(.16,1,.3,1) both;

}



@keyframes aaBrandEntrance {

    from {

        opacity: 0;

        transform: translateY(-10px);

        filter: blur(4px);

    }

    to {

        opacity: 1;

        transform: translateY(0);

        filter: blur(0);

    }

}



/* Inputs get a subtle lift rather than an abrupt state change. */

.stSelectbox > div > div,

.stMultiSelect > div > div,

.stTextInput > div > div {

    transition:

        border-color .22s ease,

        box-shadow .22s ease,

        transform .22s ease;

}



.stSelectbox > div > div:hover,

.stMultiSelect > div > div:hover,

.stTextInput > div > div:hover {

    transform: translateY(-1px);

    border-color: rgba(85,226,176,.18) !important;

    box-shadow: 0 8px 26px rgba(0,0,0,.16);

}



/* Reduced-motion accessibility. */

@media (prefers-reduced-motion: reduce) {

    html { scroll-behavior: auto; }



    *,

    *::before,

    *::after {

        animation-duration: .001ms !important;

        animation-iteration-count: 1 !important;

        transition-duration: .001ms !important;

    }



    body::before {

        display: none;

    }

}



.aa-page-chip {

    display: inline-flex;

    align-items: center;

    gap: 8px;

    padding: 8px 12px;

    border: 1px solid rgba(255,255,255,.07);

    border-radius: 999px;

    background: rgba(255,255,255,.035);

    color: #9eabb9;

    font-size: .72rem;

    letter-spacing: .11em;

    text-transform: uppercase;

    font-weight: 700;

}



.aa-page-chip .dot {

    width: 7px;

    height: 7px;

    border-radius: 50%;

    background: var(--aa-accent);

    box-shadow: 0 0 14px rgba(85,226,176,.75);

}



.aa-section-title {

    margin-top: .45rem;

    margin-bottom: .1rem;

}



.aa-section-subtitle {

    color: #7f8d9d;

    margin-bottom: 1rem;

}



.aa-note {

    padding: 16px 18px;

    border-radius: 15px;

    background: rgba(255,255,255,.026);

    border: 1px solid rgba(255,255,255,.06);

    color: #9daab8;

}



.aa-insight {

    padding: 21px 23px;

    border-radius: 19px;

    background:

        linear-gradient(135deg, rgba(85,226,176,.075), rgba(90,168,255,.035));

    border: 1px solid rgba(85,226,176,.12);

}



@media (max-width: 900px) {

    .block-container {

        padding-left: 1rem;

        padding-right: 1rem;

    }

}



/* =========================================================
   AIR AWARE // CINEMATIC BRAND SYSTEM
   ========================================================= */

.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background:
        radial-gradient(900px 500px at 78% 7%, rgba(54,159,255,.12), transparent 64%),
        radial-gradient(760px 520px at 8% 60%, rgba(40,238,182,.10), transparent 63%),
        radial-gradient(680px 500px at 88% 78%, rgba(137,88,255,.10), transparent 68%),
        linear-gradient(118deg, rgba(3,9,15,.30), transparent 28%, rgba(8,22,34,.16) 61%, rgba(17,7,35,.12));
    animation: aaAmbientShift 15s ease-in-out infinite alternate;
}

.stApp::after {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: .27;
    background-image:
        radial-gradient(circle at 12% 22%, rgba(255,255,255,.8) 0 1px, transparent 1.7px),
        radial-gradient(circle at 31% 78%, rgba(113,214,255,.62) 0 1px, transparent 1.7px),
        radial-gradient(circle at 80% 26%, rgba(169,134,255,.60) 0 1px, transparent 1.7px),
        radial-gradient(circle at 91% 76%, rgba(119,255,210,.52) 0 1px, transparent 1.7px);
    background-size: 240px 240px, 320px 320px, 410px 410px, 280px 280px;
    animation: aaStarDrift 28s linear infinite;
}

@keyframes aaAmbientShift {
    from { transform: scale(1) translate3d(0,0,0); filter: saturate(1); }
    to { transform: scale(1.045) translate3d(-1.2%,1%,0); filter: saturate(1.18); }
}

@keyframes aaStarDrift {
    from { transform: translate3d(0,0,0); }
    to { transform: translate3d(-24px,16px,0); }
}

.block-container {
    position: relative;
    z-index: 3;
}

[data-testid="stSidebar"] {
    position: relative;
    z-index: 4;
}

.aa-brand {
    position: relative;
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 6px 0 10px;
}

.aa-logo-orb {
    width: 66px;
    height: 66px;
    flex: 0 0 66px;
    filter: drop-shadow(0 0 22px rgba(67,216,255,.20));
    animation: aaLogoFloat 4.5s ease-in-out infinite;
}

.aa-logo-orb svg {
    width: 100%;
    height: 100%;
    display: block;
}

@keyframes aaLogoFloat {
    0%,100% { transform: translateY(0) rotate(0deg); }
    50% { transform: translateY(-3px) rotate(2.2deg); }
}

.aa-brand-wordmark { min-width: 0; }

.aa-brand-name {
    font-size: 24px;
    font-weight: 900;
    letter-spacing: -.06em;
    line-height: .96;
    color: #f2f8fb;
}

.aa-brand-name span {
    background: linear-gradient(105deg, #f6f9fb 5%, #91f7d9 48%, #60c4ff 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.aa-brand-name em {
    display: block;
    margin-top: 5px;
    font-style: normal;
    font-size: 8px;
    font-weight: 900;
    letter-spacing: .44em;
    color: #73879a;
}

.aa-brand-tagline {
    margin-top: 8px;
    color: #73879b;
    font-size: 9px;
}

.aa-main-header {
    position: relative;
    padding: 3px 0 6px;
}

.aa-main-header::before {
    content: "";
    position: absolute;
    left: -40px;
    top: -25px;
    width: 520px;
    height: 250px;
    background: radial-gradient(circle, rgba(70,190,255,.10), transparent 68%);
    filter: blur(20px);
    z-index: -1;
    animation: aaHeaderPulse 7s ease-in-out infinite;
}

@keyframes aaHeaderPulse {
    0%,100% { opacity: .65; transform: scale(1); }
    50% { opacity: 1; transform: scale(1.06); }
}

.aa-main-kicker {
    color: #778a9e;
    font-size: 8px;
    font-weight: 850;
    letter-spacing: .28em;
    text-transform: uppercase;
    margin-bottom: 11px;
}

.aa-main-title {
    font-size: clamp(2.8rem, 4.4vw, 4.7rem);
    line-height: .90;
    font-weight: 900;
    letter-spacing: -.08em;
    color: #f6f9fc;
    text-shadow: 0 0 42px rgba(94,190,255,.07);
}

.aa-main-title span {
    background: linear-gradient(105deg, #f7fafc 8%, #8df5d6 46%, #63c2ff 84%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.aa-main-title strong { font-weight: 900; color: #edf5fa; }

.aa-main-subtitle {
    margin-top: 14px;
    color: #8496a9;
    font-size: 13px;
}

.aa-feature-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 18px;
}

.aa-feature-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 8px 11px;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,.07);
    background: linear-gradient(135deg, rgba(255,255,255,.035), rgba(255,255,255,.014));
    color: #aebbc7;
    font-size: 9px;
    font-weight: 750;
    backdrop-filter: blur(14px);
    box-shadow: inset 0 1px 0 rgba(255,255,255,.025);
    transition: transform .24s ease, border-color .24s ease, box-shadow .24s ease, background .24s ease;
}

.aa-feature-pill:hover {
    transform: translateY(-3px);
    border-color: rgba(100,196,255,.24);
    background: rgba(255,255,255,.05);
    box-shadow: 0 14px 32px rgba(0,0,0,.18), 0 0 24px rgba(82,190,255,.045);
}

.aa-pill-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    box-shadow: 0 0 10px currentColor;
}
.aa-pill-dot.cyan { color: #55e2b0; background: #55e2b0; }
.aa-pill-dot.blue { color: #5aa8ff; background: #5aa8ff; }
.aa-pill-dot.violet { color: #9a7dff; background: #9a7dff; }
.aa-pill-dot.green { color: #63e5a6; background: #63e5a6; }

@media (max-width: 720px) {
    .aa-main-title { font-size: 2.6rem; }
    .aa-feature-row { gap: 6px; }
}

</style>

""",

    unsafe_allow_html=True,

)





# ==========================================================

# DATA / MODEL LOADERS

# ==========================================================



@st.cache_data


def _estimate_chip(chip: str, details: str) -> None:
    """Short honest label, with the full caveat one click away."""
    st.markdown(f"**`{chip}`**")
    with st.expander("How reliable is this?"):
        st.write(details)


def load_historical_data():

    path = BASE_DIR / "data" / "ml_data.csv"

    df = pd.read_csv(path)

    df["Date"] = pd.to_datetime(df["Date"])

    return df





@st.cache_resource

def load_historical_model():

    path = BASE_DIR / "models" / "airaware_random_forest_v3.joblib"

    return joblib.load(path)





@st.cache_resource

def load_live_model():

    path = BASE_DIR / "models" / "airaware_live_rf.joblib"

    return joblib.load(path)





@st.cache_data(ttl=600)

def load_locations():

    return _stored("locs", "all", 3600, get_available_locations)


def _prefetch_popular_stations(count=3, refresh_seconds=3600):
    """Keep the first stations in the selector warm so their views skip OpenAQ waits."""
    from hourly_compat import fetch_hourly_station_data
    from live_air import auth_blocked
    while True:
        if auth_blocked():
            _time.sleep(refresh_seconds)
            continue
        try:
            locations = _stored("locs", "all", 3600, get_available_locations)[:count]
            for loc in locations:
                sid = int(loc["id"])
                try:
                    _stored("air", sid, 900, lambda: get_live_air_quality(sid, loc))
                    _stored("hourly", sid, 10800, lambda: fetch_hourly_station_data(
                        get_cpcb_averaged_air_quality, sid, history_days=30))
                except Exception:
                    continue
        except Exception:
            pass
        _time.sleep(refresh_seconds)


_start_prefetch_once(_prefetch_popular_stations)





@st.cache_data(ttl=900)

def load_location_air(location_id, location_data):

    data = _stored("air", int(location_id), 900,
                   lambda: get_live_air_quality(location_id, location_data))

    aqi_result = estimate_cpcb_style_aqi(data["pollutants"])



    return {

        "location_id": data["location_id"],

        "location": data["location"],

        "locality": data["locality"],

        "provider": data["provider"],

        "latitude": data["latitude"],

        "longitude": data["longitude"],

        "timestamp": data["timestamp"],

        "age_hours": data["age_hours"],

        "freshness": get_freshness_label(data["age_hours"]),

        "pollutants": data["pollutants"],

        "aqi": aqi_result["aqi"],

        "category": get_aqi_category(aqi_result["aqi"]),

        "subindices": aqi_result["subindices"],

    }





@st.cache_data(ttl=3600)

def load_hourly_aqi(location_id):

    """Cache validated hourly station data to limit provider requests."""

    from hourly_compat import fetch_hourly_station_data

    # Prefer a 30-day station history for trend features. Some already-running
    # Streamlit workers may temporarily have an older live_air.py without the
    # history_days keyword; retry that older signature for the rolling 24-hour
    # AQI rather than failing the entire live-monitoring panel.
    coverage = _stored("hourly", int(location_id), 10800, lambda: fetch_hourly_station_data(
        get_cpcb_averaged_air_quality,
        location_id,
        history_days=30,
    ))

    estimate = estimate_cpcb_style_aqi(coverage.get("averages", {}))

    return {

        "coverage": coverage,

        "aqi": estimate.get("aqi") if coverage.get("eligible") else None,

        "subindices": estimate.get("subindices", {}),

    }





def historical_aqi_category(aqi):

    if aqi <= 50:

        return "Good"

    if aqi <= 100:

        return "Satisfactory"

    if aqi <= 200:

        return "Moderate"

    if aqi <= 300:

        return "Poor"

    if aqi <= 400:

        return "Very Poor"

    return "Severe"





def format_age(hours):

    if hours < 1:

        return f"{hours * 60:.0f} minutes ago"

    if hours < 24:

        return f"{hours:.1f} hours ago"

    return f"{hours / 24:.1f} days ago"





def safe_float(value):

    try:

        if value is None or pd.isna(value):

            return None

        return float(value)

    except (TypeError, ValueError):

        return None





# ==========================================================

# HIGH-END ANIMATED HERO

# GSAP + Three.js loaded from official CDN packages.

# ==========================================================



def render_animated_hero(

    current_aqi,

    category,

    location_text,

    freshness,

    tomorrow_prediction,

    provider,
    movement_data=None,
    forecast_method="Unavailable",

):

    """

    High-end browser hero.



    Essential data is rendered server-side so the dashboard never depends

    on an animation CDN for correctness. GSAP and Three.js enhance the

    experience when the browser can load them.

    """



    actual_aqi = None

    if current_aqi is not None:

        try:

            actual_aqi = max(0.0, min(float(current_aqi), 500.0))

        except (TypeError, ValueError):

            actual_aqi = None



    if actual_aqi is None:

        aqi_display = "—"

        progress = 0

    else:

        aqi_display = f"{actual_aqi:.0f}"

        progress = actual_aqi / 500



    tomorrow = None

    if tomorrow_prediction is not None:

        try:

            tomorrow = max(0, min(int(round(float(tomorrow_prediction))), 500))

        except (TypeError, ValueError):

            tomorrow = None



    if actual_aqi is not None and tomorrow is not None:

        delta = int(tomorrow - round(actual_aqi))



        if delta > 5:

            delta_text = f"↑ {delta:+d}"

            direction_text = "Expected to worsen"

        elif delta < -5:

            delta_text = f"↓ {delta:+d}"

            direction_text = "Expected to improve"

        else:

            delta_text = f"→ {delta:+d}"

            direction_text = "Expected to remain similar"

    else:

        delta_text = "—"

        direction_text = "Forecast unavailable"



    tomorrow_text = "—" if tomorrow is None else str(tomorrow)
    movement_data = movement_data or {}
    if movement_data.get("available"):
        movement_delta = float(movement_data["delta"])
        if movement_delta > 5:
            delta_text = f"↑ {movement_delta:+.0f} / 24h"
        elif movement_delta < -5:
            delta_text = f"↓ {movement_delta:+.0f} / 24h"
        else:
            delta_text = f"→ {movement_delta:+.0f} / 24h"
    else:
        delta_text = "Waiting for 48h data"
    forecast_method = str(forecast_method or "Unavailable")
    forecast_label = ("Tomorrow · ML validated" if forecast_method == "Validated station ML"
                      else "Tomorrow · experimental ML" if forecast_method == "Experimental station ML"
                      else "Tomorrow · experimental ML · thin input" if forecast_method == "Experimental station ML (thin input)"
                      else "Tomorrow · experimental ML · modelled input" if forecast_method == "Experimental modelled-input ML"
                      else "Tomorrow · recent-trend reference" if forecast_method == "Trend reference"
                      else "Tomorrow · persistence baseline" if forecast_method == "Persistence baseline"
                      else "Tomorrow · snapshot reference" if forecast_method == "Snapshot reference"
                      else "Tomorrow forecast")

    category_key = str(category or "Unavailable").strip().lower()



    accent_map = {

        "good": "#55e2b0",

        "satisfactory": "#63d2ff",

        "moderate": "#f2cf69",

        "poor": "#ff9d67",

        "very poor": "#ff687f",

        "severe": "#b784ff",

        "unavailable": "#7f8b99",

    }



    accent = accent_map.get(

        category_key,

        "#55e2b0",

    )



    safe_location = escape(str(location_text or "Unknown station"))

    safe_provider = escape(str(provider or "Unknown"))

    safe_freshness = escape(str(freshness or "Unknown"))
    safe_forecast_label = escape(forecast_label)
    safe_forecast_method = escape(forecast_method)

    safe_category = escape(str(category or "Unavailable"))



    html = f"""

<!DOCTYPE html>

<html>

<head>

<meta charset="UTF-8">

<meta name="viewport" content="width=device-width, initial-scale=1">

<style>

* {{

    box-sizing: border-box;

}}



html, body {{

    width: 100%;

    height: 100%;

    margin: 0;

    overflow: hidden;

    background: transparent;

    font-family:

        Inter,

        system-ui,

        -apple-system,

        BlinkMacSystemFont,

        "Segoe UI",

        sans-serif;

}}



.aa-hero {{

    --hero-accent: {accent};



    position: relative;

    width: 100%;

    height: 100%;

    min-height: 560px;

    overflow: hidden;



    border-radius: 30px;

    border: 1px solid rgba(255,255,255,.09);



    background:

        radial-gradient(

            circle at 50% 43%,

            color-mix(

                in srgb,

                var(--hero-accent) 9%,

                transparent

            ),

            transparent 27%

        ),

        radial-gradient(

            circle at 12% 10%,

            rgba(90,168,255,.045),

            transparent 30%

        ),

        linear-gradient(

            135deg,

            rgba(7,13,20,.96),

            rgba(4,9,14,.985)

        );



    box-shadow:

        0 34px 100px rgba(0,0,0,.42),

        inset 0 1px 0 rgba(255,255,255,.04);

}}



#aa-canvas {{

    position: absolute;

    inset: 0;

    width: 100%;

    height: 100%;

    opacity: .82;

    z-index: 0;

    pointer-events: none;

}}



.aa-noise {{

    position: absolute;

    inset: 0;

    z-index: 1;

    pointer-events: none;

    opacity: .16;

    background-image:

        radial-gradient(

            rgba(255,255,255,.055) .6px,

            transparent .7px

        );

    background-size: 4px 4px;

    mix-blend-mode: screen;

}}



.aa-sweep {{

    position: absolute;

    top: -20%;

    left: -35%;

    width: 35%;

    height: 160%;

    z-index: 2;

    pointer-events: none;

    transform: rotate(14deg);

    background: linear-gradient(

        90deg,

        transparent,

        rgba(255,255,255,.035),

        transparent

    );

    animation: aaSweep 7.5s ease-in-out infinite;

}}



@keyframes aaSweep {{

    0%, 70% {{

        transform: translateX(0) rotate(14deg);

        opacity: 0;

    }}

    82% {{

        opacity: .8;

    }}

    100% {{

        transform: translateX(430%) rotate(14deg);

        opacity: 0;

    }}

}}



.aa-hud {{

    position: absolute;

    inset: 0;

    z-index: 5;



    display: grid;

    grid-template-columns: 1fr minmax(300px, 1.2fr) 1fr;

    grid-template-rows: auto 1fr auto;



    padding: 31px;

    gap: 18px;

}}



.aa-top {{

    grid-column: 1 / -1;



    display: flex;

    align-items: center;

    justify-content: space-between;

    gap: 18px;

}}



.aa-eyebrow {{

    color: #7e8c9e;

    font-size: 10px;

    font-weight: 800;

    letter-spacing: .20em;

    text-transform: uppercase;

}}



.aa-live-badge {{

    display: inline-flex;

    align-items: center;

    gap: 8px;



    padding: 8px 11px;

    border-radius: 999px;



    color: #9daab8;

    font-size: 9px;

    font-weight: 750;

    letter-spacing: .08em;

    text-transform: uppercase;



    background: rgba(255,255,255,.025);

    border: 1px solid rgba(255,255,255,.065);

    backdrop-filter: blur(14px);

}}



.aa-live-dot {{

    width: 7px;

    height: 7px;

    border-radius: 50%;



    background: var(--hero-accent);

    box-shadow:

        0 0 9px var(--hero-accent),

        0 0 21px color-mix(

            in srgb,

            var(--hero-accent) 55%,

            transparent

        );



    animation: aaBlink 2s ease-in-out infinite;

}}



@keyframes aaBlink {{

    0%, 100% {{

        opacity: 1;

        transform: scale(1);

    }}

    50% {{

        opacity: .42;

        transform: scale(.72);

    }}

}}



.aa-side {{

    display: flex;

    flex-direction: column;

    justify-content: center;

    gap: 14px;

}}



.aa-panel-label {{

    color: #748294;

    font-size: 9px;

    font-weight: 800;

    letter-spacing: .16em;

    text-transform: uppercase;

}}



.aa-panel-value {{

    color: #edf3f8;

    font-size: 19px;

    line-height: 1.2;

    font-weight: 750;

    letter-spacing: -.025em;

}}



.aa-panel-meta {{

    margin-top: -6px;

    color: #7b8a9a;

    font-size: 10px;

    line-height: 1.5;

}}



.aa-side-card {{

    padding: 17px 18px;

    border-radius: 18px;



    background:

        linear-gradient(

            140deg,

            rgba(255,255,255,.042),

            rgba(255,255,255,.018)

        );



    border: 1px solid rgba(255,255,255,.065);

    backdrop-filter: blur(14px);



    box-shadow:

        inset 0 1px 0 rgba(255,255,255,.025),

        0 14px 34px rgba(0,0,0,.15);



    transition:

        transform .25s cubic-bezier(.16,1,.3,1),

        border-color .25s ease,

        background .25s ease;

}}



.aa-side-card:hover {{

    transform: translateY(-4px);

    border-color: color-mix(

        in srgb,

        var(--hero-accent) 30%,

        rgba(255,255,255,.065)

    );

    background: rgba(255,255,255,.052);

}}



.aa-center {{

    position: relative;



    display: flex;

    align-items: center;

    justify-content: center;

}}



.aa-orbit {{

    position: absolute;

    width: 330px;

    height: 330px;

    border: 1px solid rgba(255,255,255,.035);

    border-radius: 50%;

    animation: aaOrbit 18s linear infinite;

}}



.aa-orbit::before,

.aa-orbit::after {{

    content: "";

    position: absolute;

    border-radius: 50%;

    background: var(--hero-accent);

    box-shadow:

        0 0 17px var(--hero-accent),

        0 0 35px color-mix(

            in srgb,

            var(--hero-accent) 42%,

            transparent

        );

}}



.aa-orbit::before {{

    width: 5px;

    height: 5px;

    top: 16px;

    left: 50%;

}}



.aa-orbit::after {{

    width: 3px;

    height: 3px;

    bottom: 33px;

    right: 14px;

}}



@keyframes aaOrbit {{

    to {{

        transform: rotate(360deg);

    }}

}}



.aa-ring {{

    position: relative;

    width: 280px;

    height: 280px;

    padding: 10px;



    border-radius: 50%;



    background:

        conic-gradient(

            var(--hero-accent) {progress * 100}%,

            rgba(255,255,255,.045) 0

        );



    box-shadow:

        0 0 75px color-mix(

            in srgb,

            var(--hero-accent) 16%,

            transparent

        ),

        inset 0 0 35px rgba(0,0,0,.50);



    animation:

        aaRingEntrance 1.25s

        cubic-bezier(.16,1,.3,1) both,

        aaRingGlow 3s ease-in-out 1.3s infinite;

}}



@keyframes aaRingEntrance {{

    from {{

        opacity: 0;

        transform: scale(.68) rotate(-90deg);

    }}

    to {{

        opacity: 1;

        transform: scale(1) rotate(0);

    }}

}}



@keyframes aaRingGlow {{

    0%, 100% {{

        filter: drop-shadow(

            0 0 7px

            color-mix(in srgb, var(--hero-accent) 15%, transparent)

        );

    }}

    50% {{

        filter: drop-shadow(

            0 0 18px

            color-mix(in srgb, var(--hero-accent) 26%, transparent)

        );

    }}

}}



.aa-ring-inner {{

    width: 100%;

    height: 100%;



    border-radius: 50%;



    display: flex;

    flex-direction: column;

    align-items: center;

    justify-content: center;



    background:

        radial-gradient(

            circle at 48% 33%,

            rgba(34,48,61,.97),

            rgba(5,10,16,.99)

        );



    border: 1px solid rgba(255,255,255,.06);



    box-shadow:

        inset 0 0 48px rgba(0,0,0,.52),

        inset 0 1px 0 rgba(255,255,255,.025);

}}



.aa-aqi-number {{

    color: #f5f8fb;

    font-size: 82px;

    line-height: .92;

    font-weight: 850;

    letter-spacing: -.085em;

    text-shadow: 0 0 35px rgba(255,255,255,.055);

}}



.aa-aqi-label {{

    margin-top: 14px;

    color: var(--hero-accent);

    font-size: 12px;

    font-weight: 850;

    letter-spacing: .21em;

    text-transform: uppercase;

}}



.aa-subline {{

    margin-top: 10px;

    color: #7f8d9d;

    font-size: 10px;

    text-align: center;

}}



.aa-forecast-value {{

    color: #f2f6f9;

    font-size: 30px;

    line-height: 1;

    font-weight: 800;

    letter-spacing: -.045em;

}}



.aa-forecast-direction {{

    margin-top: 7px;

    color: #7f8c9c;

    font-size: 10px;

}}



.aa-bottom {{

    grid-column: 1 / -1;



    display: grid;

    grid-template-columns: repeat(3, 1fr);

    gap: 12px;

}}



.aa-stat {{

    padding: 14px 16px;

    border-radius: 15px;

    background: rgba(255,255,255,.027);

    border: 1px solid rgba(255,255,255,.055);

}}



.aa-stat-label {{

    color: #707f90;

    font-size: 8px;

    font-weight: 800;

    letter-spacing: .15em;

    text-transform: uppercase;

}}



.aa-stat-value {{

    margin-top: 5px;

    color: #dfe7ee;

    font-size: 15px;

    font-weight: 720;

}}



.aa-provider {{

    position: absolute;

    left: 31px;

    bottom: 7px;



    color: rgba(130,145,158,.52);

    font-size: 8px;

    letter-spacing: .08em;

    text-transform: uppercase;

}}



.aa-corner {{

    position: absolute;

    right: 28px;

    top: 28px;

    width: 66px;

    height: 66px;

    border-top: 1px solid rgba(255,255,255,.07);

    border-right: 1px solid rgba(255,255,255,.07);

    border-radius: 0 14px 0 0;

    opacity: .65;

}}



@media (max-width: 820px) {{

    .aa-hud {{

        grid-template-columns: 1fr;

        grid-template-rows: auto auto auto auto;

        padding: 22px;

    }}



    .aa-top,

    .aa-bottom {{

        grid-column: 1;

    }}



    .aa-side {{

        display: grid;

        grid-template-columns: 1fr 1fr;

    }}



    .aa-center {{

        min-height: 315px;

    }}



    .aa-ring {{

        width: 225px;

        height: 225px;

    }}



    .aa-aqi-number {{

        font-size: 64px;

    }}



    .aa-orbit {{

        width: 270px;

        height: 270px;

    }}



    .aa-bottom {{

        grid-template-columns: 1fr;

    }}

}}

</style>

</head>



<body>

<div class="aa-hero">



    <canvas id="aa-canvas"></canvas>

    <div class="aa-noise"></div>

    <div class="aa-sweep"></div>

    <div class="aa-corner"></div>



    <div class="aa-hud">



        <div class="aa-top">

            <div class="aa-eyebrow">

                CURRENT AIR QUALITY · LIVE MONITORING

            </div>



            <div class="aa-live-badge">

                <span class="aa-live-dot"></span>

                {safe_freshness}

            </div>

        </div>



        <div class="aa-side">



            <div class="aa-side-card">

                <div class="aa-panel-label">

                    Monitoring Station

                </div>

                <div class="aa-panel-value">

                    📍 {safe_location}

                </div>

            </div>



            <div class="aa-side-card">

                <div class="aa-panel-label">

                    Air Quality State

                </div>

                <div class="aa-panel-value">

                    {safe_category}

                </div>

            </div>



        </div>



        <div class="aa-center">



            <div class="aa-orbit"></div>



            <div class="aa-ring">



                <div class="aa-ring-inner">



                    <div class="aa-aqi-number">

                        {aqi_display}

                    </div>



                    <div class="aa-aqi-label">

                        {safe_category}

                    </div>



                    <div class="aa-subline">

                        AirAware current estimate

                    </div>



                </div>



            </div>



        </div>



        <div class="aa-side">



            <div class="aa-side-card">

                <div class="aa-panel-label">

                    {safe_forecast_label}

                </div>

                <div class="aa-forecast-value">

                    {tomorrow_text}

                </div>

            </div>



            <div class="aa-side-card">

                <div class="aa-panel-label">

                    AQI Movement

                </div>

                <div class="aa-panel-value">

                    {delta_text}

                </div>

            </div>



        </div>



        <div class="aa-bottom">



            <div class="aa-stat">

                <div class="aa-stat-label">Source</div>

                <div class="aa-stat-value">{safe_provider}</div>

            </div>



            <div class="aa-stat">

                <div class="aa-stat-label">System</div>

                <div class="aa-stat-value">{safe_forecast_method}</div>

            </div>



            <div class="aa-stat">

                <div class="aa-stat-label">Mode</div>

                <div class="aa-stat-value">Research Prototype</div>

            </div>



        </div>



    </div>

</div>



<script src="https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.min.js"></script>

<script src="https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"></script>



<script>

(() => {{

    const hero = document.querySelector(".aa-hero");

    const canvas = document.getElementById("aa-canvas");



    // --------------------------------------------------

    // THREE.JS ATMOSPHERIC FIELD

    // --------------------------------------------------



    function startThree() {{

        if (!window.THREE) {{

            return;

        }}



        let renderer;



        try {{

            renderer = new THREE.WebGLRenderer({{

                canvas,

                antialias: true,

                alpha: true,

                powerPreference: "high-performance"

            }});

        }} catch (error) {{

            console.warn("AirAware WebGL fallback:", error);

            return;

        }}



        const width = hero.clientWidth;

        const height = hero.clientHeight;



        renderer.setPixelRatio(

            Math.min(window.devicePixelRatio || 1, 1.7)

        );



        renderer.setSize(width, height, false);



        const scene = new THREE.Scene();



        const camera = new THREE.PerspectiveCamera(

            42,

            width / height,

            .1,

            100

        );



        camera.position.z = 13;



        const count = 1500;

        const positions = new Float32Array(count * 3);

        const phases = new Float32Array(count);



        for (let i = 0; i < count; i++) {{

            const i3 = i * 3;



            positions[i3] =

                (Math.random() - .5) * 16;



            positions[i3 + 1] =

                (Math.random() - .5) * 10;



            positions[i3 + 2] =

                -Math.random() * 20;



            phases[i] =

                Math.random() * Math.PI * 2;

        }}



        const geometry =

            new THREE.BufferGeometry();



        geometry.setAttribute(

            "position",

            new THREE.BufferAttribute(

                positions,

                3

            )

        );



        const material =

            new THREE.PointsMaterial({{

                color: new THREE.Color("{accent}"),

                size: .032,

                transparent: true,

                opacity: .42,

                depthWrite: false

            }});



        const points =

            new THREE.Points(

                geometry,

                material

            );



        scene.add(points);



        const secondaryMaterial =

            material.clone();



        secondaryMaterial.color.set(

            0x5aa8ff

        );



        secondaryMaterial.opacity = .11;

        secondaryMaterial.size = .052;



        const secondary =

            new THREE.Points(

                geometry.clone(),

                secondaryMaterial

            );



        secondary.position.z = -3.5;

        scene.add(secondary);



        let mouseX = 0;

        let mouseY = 0;

        let targetX = 0;

        let targetY = 0;



        hero.addEventListener(

            "pointermove",

            (event) => {{

                const rect =

                    hero.getBoundingClientRect();



                targetX =

                    ((event.clientX - rect.left) / rect.width - .5);



                targetY =

                    ((event.clientY - rect.top) / rect.height - .5);

            }}

        );



        hero.addEventListener(

            "pointerleave",

            () => {{

                targetX = 0;

                targetY = 0;

            }}

        );



        const clock =

            new THREE.Clock();



        function render() {{

            requestAnimationFrame(render);



            const t =

                clock.getElapsedTime();



            mouseX +=

                (targetX - mouseX) * .025;



            mouseY +=

                (targetY - mouseY) * .025;



            points.rotation.y += .00022;

            secondary.rotation.y -= .00012;



            points.position.x =

                mouseX * .34;



            points.position.y =

                -mouseY * .22;



            secondary.position.x =

                -mouseX * .20;



            const array =

                geometry.attributes.position.array;



            for (let i = 0; i < count; i++) {{

                const i3 = i * 3;



                array[i3] +=

                    Math.sin(

                        t * .18 + phases[i]

                    ) * .00018;



                array[i3 + 1] +=

                    Math.cos(

                        t * .22 + phases[i]

                    ) * .00035;

            }}



            geometry.attributes.position.needsUpdate = true;



            renderer.render(

                scene,

                camera

            );

        }}



        render();



        window.addEventListener(

            "resize",

            () => {{

                const w =

                    hero.clientWidth;



                const h =

                    hero.clientHeight;



                renderer.setSize(

                    w,

                    h,

                    false

                );



                camera.aspect =

                    w / h;



                camera.updateProjectionMatrix();

            }}

        );

    }}



    // --------------------------------------------------

    // GSAP ENHANCEMENT

    // Essential content is already visible in HTML.

    // --------------------------------------------------



    function startGSAP() {{

        if (!window.gsap) {{

            return;

        }}



        gsap.fromTo(

            ".aa-top",

            {{ opacity: 0, y: -12 }},

            {{

                opacity: 1,

                y: 0,

                duration: .65,

                ease: "power3.out"

            }}

        );



        gsap.fromTo(

            ".aa-side-card",

            {{

                opacity: 0,

                y: 18

            }},

            {{

                opacity: 1,

                y: 0,

                duration: .7,

                stagger: .10,

                delay: .15,

                ease: "power3.out"

            }}

        );



        gsap.fromTo(

            ".aa-bottom .aa-stat",

            {{

                opacity: 0,

                y: 16

            }},

            {{

                opacity: 1,

                y: 0,

                duration: .55,

                stagger: .09,

                delay: .35,

                ease: "power3.out"

            }}

        );



        gsap.to(

            ".aa-orbit",

            {{

                rotate: 360,

                duration: 19,

                repeat: -1,

                ease: "none"

            }}

        );

    }}



    startThree();

    startGSAP();

}})();

</script>

</body>

</html>

"""



    components.html(

        html,

        height=585,

        scrolling=False,

    )





# ==========================================================

# LOAD MAIN DATA

# ==========================================================



df = load_historical_data()

# The historical model is large, so load it only when the user opens
# Historical Research. Keeping it out of the default Latest Air startup
# reduces memory pressure on small hosting instances.
historical_model = None





# ==========================================================

# SIDEBAR

# ==========================================================



st.sidebar.markdown(
    """
    <div class="aa-brand">
        <div class="aa-logo-orb">
            <svg viewBox="0 0 120 120" aria-hidden="true">
                <defs>
                    <linearGradient id="aaLogoGrad" x1="20" y1="15" x2="100" y2="105" gradientUnits="userSpaceOnUse">
                        <stop offset="0" stop-color="#7cf7d0"/>
                        <stop offset="0.48" stop-color="#39c6ff"/>
                        <stop offset="1" stop-color="#6770ff"/>
                    </linearGradient>
                    <filter id="aaGlow">
                        <feGaussianBlur stdDeviation="2.5" result="blur"/>
                        <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
                    </filter>
                </defs>
                <circle cx="60" cy="60" r="45" fill="#06111a" stroke="url(#aaLogoGrad)" stroke-width="5" filter="url(#aaGlow)"/>
                <path d="M29 64c17-1 34-8 46-21 4-4 8-9 11-15" fill="none" stroke="#7cf7d0" stroke-width="3.2" stroke-linecap="round"/>
                <path d="M34 42c13 3 24 11 31 22 5 8 9 17 16 24" fill="none" stroke="#39c6ff" stroke-width="3.2" stroke-linecap="round"/>
                <path d="M33 78c13-2 25-1 36 3 7 2 13 6 19 11" fill="none" stroke="#6770ff" stroke-width="3.2" stroke-linecap="round"/>
                <path d="M61 27c-5 11-5 23-1 34 3 9 8 18 16 27" fill="none" stroke="#dffeff" stroke-opacity=".72" stroke-width="2" stroke-linecap="round"/>
                <circle cx="92" cy="28" r="3.5" fill="#7cf7d0"/>
            </svg>
        </div>
        <div class="aa-brand-wordmark">
            <div class="aa-brand-name"><span>AirAware</span> <em>INDIA</em></div>
            <div class="aa-brand-tagline">Clean Air. Smarter Tomorrows.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.caption("Environmental ML research platform")

st.sidebar.divider()



page = st.sidebar.radio(

    "Navigate",

    [

        "Latest Air",

        "Historical Research",

        "Model Performance",

    ],

)



def _set_monitoring_station(label: str) -> None:
    """Update the station selector before Streamlit reruns the page."""
    st.session_state["monitoring_station_selector"] = label


import time as _aa_time
_AA_STAMPS = [("script_start_to_sidebar_done", _aa_time.perf_counter())]
def _aa_stamp(name):
    _AA_STAMPS.append((name, _aa_time.perf_counter()))

selected_location = None



if page == "Latest Air":

    try:

        available_locations = load_locations()



        if available_locations:

            location_options = {}



            for location in available_locations:

                name = location.get(

                    "name",

                    f"Station {location['id']}",

                )

                locality = location.get("locality", "")



                label = (

                    f"{name} — {locality}"

                    if locality

                    else name

                )



                if label in location_options:

                    label = f"{label} (ID {location['id']})"



                location_options[label] = location



            selected_label = st.sidebar.selectbox(
                "📍 Monitoring Station",
                list(location_options.keys()),
                key="monitoring_station_selector",
            )



            selected_location = location_options[selected_label]



            st.sidebar.caption(

                f"{len(available_locations)} recent stations available"

            )



        else:

            st.sidebar.warning(

                "No recent monitoring stations found."

            )



    except Exception as error:

        st.sidebar.error(

            "Unable to load monitoring stations."

        )

        st.sidebar.caption(str(error))



st.sidebar.divider()

st.sidebar.caption("Research Prototype")





# ==========================================================

# GLOBAL HEADER

# ==========================================================



st.markdown(

    '<div class="aa-page-chip"><span class="dot"></span> AIR AWARE INDIA · RESEARCH PROTOTYPE</div>',

    unsafe_allow_html=True,

)



st.markdown(
    """
    <div class="aa-main-header">
        <div class="aa-main-kicker">ENVIRONMENTAL INTELLIGENCE PLATFORM</div>
        <div class="aa-main-title"><span>AirAware</span> <strong>India</strong></div>
        <div class="aa-main-subtitle">Real-time air quality. Smarter insights. Healthier tomorrows.</div>
        <div class="aa-feature-row">
            <div class="aa-feature-pill"><span class="aa-pill-dot cyan"></span>Live Monitoring</div>
            <div class="aa-feature-pill"><span class="aa-pill-dot blue"></span>AI Forecasting</div>
            <div class="aa-feature-pill"><span class="aa-pill-dot violet"></span>Historical Analysis</div>
            <div class="aa-feature-pill"><span class="aa-pill-dot green"></span>Environmental Insights</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)





# ==========================================================

# LATEST AIR

# ==========================================================



if page == "Latest Air":



    st.markdown(

        '<div class="aa-section-title"><h2>Latest Air</h2></div>',

        unsafe_allow_html=True,

    )

    st.markdown(

        '<div class="aa-section-subtitle">A living view of the selected monitoring station and AirAware short-term forecast.</div>',

        unsafe_allow_html=True,

    )



    if selected_location is None:

        st.error(explain_error("no_stations"))

        st.stop()



    try:

        _aa_stamp("load_air")
        live = load_location_air(

            selected_location["id"],

            selected_location,

        )

    except Exception as error:

        st.error(explain_error("no_data"))

        st.code(str(error))

        st.stop()



    location_text = live["location"]



    if live["locality"]:

        location_text += f" — {live['locality']}"



    age = live["age_hours"]



    if age > 24:

        st.warning(

            f"⚠️ Data is delayed: the latest available measurement "

            f"is {format_age(age)}. This is not presented as real-time official AQI."

        )



    pollutants = live["pollutants"]

    snapshot_aqi = safe_float(live["aqi"])

    snapshot_subindices = live.get("subindices", {}) or {}

    hourly_aqi = None
    hourly_result = None
    hourly_subindices = {}
    hourly_coverage = None
    hourly_error = None

    try:
        _aa_stamp("load_hourly")
        hourly_result = load_hourly_aqi(selected_location["id"])
        hourly_aqi = safe_float(hourly_result.get("aqi"))
        hourly_subindices = hourly_result.get("subindices", {}) or {}
        hourly_coverage = hourly_result.get("coverage", {})
    except Exception as error:
        hourly_error = str(error)[:240]

    # A validated hourly estimate takes priority. If coverage is inadequate,
    # retain the latest snapshot only as an explicitly labelled estimate.
    if hourly_aqi is not None:
        current_aqi = hourly_aqi
        live_subindices = hourly_subindices
        aqi_basis = "Validated OpenAQ hourly averages"
    else:
        current_aqi = snapshot_aqi
        live_subindices = snapshot_subindices
        aqi_basis = "Latest-measurement snapshot estimate"

    if current_aqi is not None and current_aqi <= 0:
        has_positive_measurement = any(
            safe_float(value) is not None and safe_float(value) > 0
            for value in pollutants.values()
        )
        if not has_positive_measurement:
            current_aqi = None

    # The legacy city-day model is never used for station forecasts. The new
    # model is eligible only after independent time and station holdouts pass.
    station_forecast = {"available": False, "reason": "A validated station-level model is not published yet."}
    # Attempt the station model even when the strict 24-hour coverage rule fails;
    # the experimental model has a labelled thin-input mode for those stations.
    if True:
        try:
            _aa_stamp("forecast")
            station_forecast = predict_station_forecast(
                int(selected_location["id"]),
                additional_observations=(
                    (hourly_result.get("coverage") or {}).get("hourly_observations", [])
                    if hourly_result else []
                ),
            )
        except Exception as error:
            station_forecast = {"available": False, "reason": str(error)[:180]}
    # Stations without usable hourly sensor feeds: fall back to the free modelled-input
    # experimental model (Open-Meteo CAMS inputs at the station location).
    if not station_forecast.get("available"):
        try:
            import station_modelled as _station_modelled
            _mlat, _mlon = safe_float(live.get("latitude")), safe_float(live.get("longitude"))
            if _mlat is not None and _mlon is not None:
                _aa_stamp("modelled")
                _mhourly = _stored(
                    "openmeteo", f"{round(_mlat, 3)},{round(_mlon, 3)}", 1800,
                    lambda: _station_modelled.fetch_open_meteo(_mlat, _mlon),
                )
                _modelled = _station_modelled.predict_modelled_forecast(_mlat, _mlon, hourly=_mhourly)
                if _modelled.get("available"):
                    station_forecast = _modelled
        except Exception as _mod_error:
            station_forecast = dict(station_forecast, modelled_error=str(_mod_error)[:120])
    snapshot_age = safe_float(live.get("age_hours"))
    snapshot_fallback = (
        safe_float(snapshot_aqi)
        if safe_float(snapshot_aqi) is not None and snapshot_age is not None
        and 0 <= snapshot_age <= 6
        else None
    )
    # Only show a next-day value when the station model is validated or
    # the monthly engine has enough recent history for a trend reference.
    # Never copy today's AQI into tomorrow's card as if it were a forecast.
    tomorrow_prediction = (
        float(station_forecast["predicted_aqi"])
        if station_forecast.get("available") else None
    )
    if not station_forecast.get("available"):
        forecast_method = "Awaiting station trend history"
    elif station_forecast.get("modelled_input"):
        forecast_method = "Experimental modelled-input ML"
    elif station_forecast.get("experimental"):
        forecast_method = ("Experimental station ML (thin input)" if station_forecast.get("thin_input")
                           else "Experimental station ML")
    else:
        forecast_method = "Validated station ML"
    movement_result = {"available": False, "reason": "Two comparable 24-hour AQI windows are needed."}
    try:
        _aa_stamp("movement")
        movement_result = calculate_station_aqi_movement(
            int(selected_location["id"]),
            additional_observations=(
                (hourly_result.get("coverage") or {}).get("hourly_observations", []) if hourly_result else []
            ),
        )
    except Exception as movement_error:
        movement_result = {"available": False, "reason": str(movement_error)[:180]}

    # Direct multi-horizon forecasts are independent of the 24-hour model.
    # Unvalidated dates remain visible as such; no recursive/fabricated values.
    monthly_outlook = {"available": False, "days": [], "reason": "Monthly model is still accumulating validated station history."}
    try:
        _aa_stamp("outlook")
        monthly_outlook = predict_remaining_month(
            int(selected_location["id"]),
            additional_observations=(
                (hourly_result.get("coverage") or {}).get("hourly_observations", [])
                if hourly_result else []
            ),
            current_snapshot_aqi=snapshot_aqi,
            snapshot_age_hours=live.get("age_hours"),
        )
    except Exception as monthly_error:
        monthly_outlook = {"available": False, "days": [], "reason": str(monthly_error)[:180]}



    # Use the rolling 30-day engine's day-1 trend reference for the hero
    # when station ML is withheld; do not label a flat persistence value as
    # tomorrow's forecast.
    monthly_tomorrow = next(
        (day for day in monthly_outlook.get("days", [])
         if int(day.get("horizon_days", -1)) == 1), None
    )
    if (not station_forecast.get("available") and monthly_tomorrow
            and monthly_tomorrow.get("status") == "trend_reference"
            and monthly_tomorrow.get("aqi") is not None):
        tomorrow_prediction = float(monthly_tomorrow["aqi"])
        forecast_method = "Trend reference"

    hero_category = (

        get_aqi_category(current_aqi)

        if current_aqi is not None

        else "Unavailable"

    )



    _sid_key = int(selected_location["id"])

    _aa_stamp("hero")
    render_animated_hero(

        current_aqi=current_aqi,

        category=hero_category,

        location_text=location_text,

        freshness=live["freshness"],

        tomorrow_prediction=tomorrow_prediction,
        movement_data=movement_result,
        forecast_method=forecast_method,
        provider="OpenAQ v3",

    )


    if hourly_aqi is not None:
        st.success(
            f"Current index uses {aqi_basis.lower()}. "
            "It is an OpenAQ-derived research estimate, not an official CPCB reading."
        )
    else:
        st.warning(
            f"Current index is a snapshot estimate, not a validated 24-hour AQI. "
            f"Hourly coverage is insufficient or unavailable. {hourly_error or ''}"
        )
        if hourly_coverage:
            st.caption(
                "Hourly coverage status: "
                + str(hourly_coverage.get("status", "unknown"))
                + ". Required: at least 3 eligible pollutants including PM2.5 or PM10."
            )

    if station_forecast.get("available"):
        if station_forecast.get("modelled_input"):
            _method = "Method: experimental ML from modelled air-quality input"
            _conf = (station_forecast.get("confidence") or {})
            _level = _conf.get("level", "unknown")
        elif station_forecast.get("thin_input"):
            _method, _level = "Method: experimental ML from thin sensor input", "lower"
        elif station_forecast.get("experimental"):
            _method, _level = "Method: experimental ML from station sensor history", "standard"
        else:
            _method, _level = "Method: station ML (passed its validation bar)", "standard"
        _lower_why = "thin sensor input" if station_forecast.get("thin_input") and not station_forecast.get("modelled_input") else "this region"
        _label = {"standard": "Confidence: standard (still experimental)",
                  "lower": f"Confidence: LOWER ({_lower_why})"}.get(_level, "Confidence: not rated")
        st.caption(f"{_method} · {_label}" + (f" · {_conf.get('note')}" if station_forecast.get("modelled_input") and _conf.get("note") else ""))
    if station_forecast.get("available") and station_forecast.get("modelled_input"):
        _estimate_chip('ML estimate · modelled input', "This station has no usable hourly sensor feed, so tomorrow's value is an experimental ML "
            "estimate built from free modelled air-quality data (Open-Meteo / CAMS) at the station's "
            "location, calibrated against sensor AQI from other stations. It beat the baselines on later dates "
            "and on unseen stations, but on only about nine test days, and in a leave-one-region-out test it "
            "won in some regions and not others. Treat it as a rough research estimate, not a validated "
            "or official CPCB forecast."
        )
        st.caption(
            f"Modelled-input AQI now: {station_forecast.get('current_aqi')} (model grid, not this station's sensor)"
        )
    elif station_forecast.get("available") and station_forecast.get("thin_input"):
        _estimate_chip('ML estimate · thin input', "Tomorrow's value is an experimental station ML estimate from THIN input: this station "
"has fewer hourly readings or pollutants than the normal rule (at least 8 hours in the "
            "last 24 for PM2.5 or PM10, instead of 16 hours for 3+ pollutants), so the input AQI may be "
            "based on a single pollutant and can understate the full index. On held-out tests with thin "
            "input the model was only about 2% better than persistence on later dates and no better on "
            "unseen stations; single-pollutant cases have too few test samples to validate. "
            "Treat it as a rough research estimate, not a validated or official CPCB forecast."
        )
        st.caption(
            f"ML input-window AQI (thin): {station_forecast.get('current_aqi')} · "
            f"Station data age: {station_forecast.get('data_age_hours')} hours"
        )
    elif station_forecast.get("available") and station_forecast.get("experimental"):
        _estimate_chip('ML estimate', "Tomorrow's value is an experimental station ML estimate. It beat the best baseline "
            "(persistence or the 3-day mean) on both held-out tests, but by only about 2-3%, "
            "below this project's 5% validation bar, on roughly nine test days. "
            "Treat it as a small-edge research estimate, not a validated or official CPCB forecast."
        )
    elif station_forecast.get("available"):
        st.success(
            "Tomorrow's station-level model forecast passed chronological and held-out-station baseline tests. "
            "OpenAQ-derived research estimate; not an official CPCB forecast."
        )
    elif forecast_method == "Trend reference":
        st.info(
            f"Tomorrow's trend reference is {round(float(tomorrow_prediction))} AQI. "
            "It uses the recent daily station AQI trajectory with a conservative fading trend; "
            "it is a research baseline, not a validated ML forecast."
        )
    elif hourly_aqi is not None:
        st.info(
            f"Tomorrow shows a persistence baseline ({round(float(hourly_aqi))}), not a validated ML prediction. "
            "The station's recent hourly history is insufficient to estimate a trend."
        )
        if station_forecast.get("reason"):
            st.caption("Station ML forecast status: " + str(station_forecast.get("reason")))
    elif snapshot_fallback is not None:
        st.info(
            f"Tomorrow shows a fresh snapshot reference ({round(snapshot_fallback)}), not a forecast. "
            "Hourly coverage is insufficient and no validated station ML model is published."
        )
        if station_forecast.get("reason"):
            st.caption("Station ML forecast status: " + str(station_forecast.get("reason")))
        st.caption(
            f"Forecast target: {station_forecast.get('target_at')} · "
            f"Station history age: {station_forecast.get('data_age_hours')} hours · "
            f"Current station-window AQI: {station_forecast.get('current_aqi')}"
        )
    else:
        st.info(
            "Tomorrow's forecast is unavailable for this station. "
            + str(station_forecast.get("reason") or
                  "More station-specific hourly history is needed before a reliable forecast can be published.")
        )

    st.markdown("### Rolling 30-day AQI outlook")
    st.caption(
        "Today plus the next 30 days, always a best guess from the data available. "
        "ML estimate = station model that beat simple baselines in testing. "
        "Research estimate = recent trend, fading toward the typical level (not ML, no error band)."
    )
    if monthly_outlook.get("available"):
        monthly_rows = []
        for day in monthly_outlook.get("days", []):
            value = day.get("aqi")
            band = (
                f"{day.get('lower_90')}–{day.get('upper_90')}"
                if day.get("lower_90") is not None else "—"
            )
            status = {
                "current_estimate": "Current reading",
                "snapshot_estimate": "Current reading",
                "validated_forecast": "Validated ML",
                "experimental_forecast": "ML estimate",
                "trend_reference": "Research estimate",
                "snapshot_reference": "Research estimate",
                "baseline_forecast": "Research estimate",
                "insufficient_trend": "Research estimate",
            }.get(day.get("status"), "No data")
            monthly_rows.append({
                "Date": day.get("date"),
                "AQI": "—" if value is None else round(float(value)),
                "P90 historical error band": band,
                "Category": day.get("category", "—"),
                "Estimate type": status,
            })
        st.dataframe(monthly_rows, hide_index=True, use_container_width=True)
        st.caption(
            f"Validated horizons: {monthly_outlook.get('validated_horizons_days', [])} · "
            f"Experimental ML horizons: {monthly_outlook.get('experimental_horizons_days', [])} · "
            f"Station data age: {monthly_outlook.get('data_age_hours')} hours · "
            "OpenAQ-derived estimates, not official CPCB forecasts."
        )
        with st.expander("What do the estimate types mean?"):
            st.markdown(
                "- **ML estimate**: a station model that beat the best simple baseline on held-out dates and "
                "unseen stations, but by under the project's 5% bar and on only about nine test days. Shown with its P90 error band.\n"
                "- **Validated ML**: passed the 5% bar on both held-out tests.\n"
                "- **Research estimate**: recent station trend fading toward the month's typical AQI. "
                "It is not a machine-learning forecast and carries no error band; it has not been validated.\n"
                "- **Current reading**: today's value from live station data.\n"
                "Nothing here is an official CPCB forecast."
            )
        try:
            import json as _lj
            _loop = _lj.loads((Path(__file__).parent / "reports" / "loop_status.json").read_text(encoding="utf-8"))
            _ok = (_loop.get("last_success_at") or "")[:10] or "not yet"
            _bad = _loop.get("failed_steps") or []
            st.caption(
                "Self-training loop: models retrain automatically as new station data arrives and publish only "
                f"if they beat the baselines on held-out tests. Last fully healthy run: {_ok}"
                + (f" · needs attention: {', '.join(_bad)}" if _bad else "") + "."
            )
        except Exception:
            pass
    else:
        st.info(
            "The monthly model is collecting station-hour history and validating "
            "each forecast horizon. No unsupported monthly values are displayed. "
            + str(monthly_outlook.get("reason", ""))
        )


    st.markdown("### Station intelligence & research validation")
    st.caption(
        "Optional tools below the live AQI: discover nearby monitoring stations and "
        "inspect the quality, coverage and averaging behind a research estimate. "
        "Neither tool silently changes the main index."
    )

    with st.expander("1 · Nearby station discovery", expanded=False):
        st.caption(
            "Searches up to 40 nearby stations within 50 km, even when city metadata is missing. "
            "Only sensor inventories are compared; readings from different stations are never combined."
        )
        if st.button(
            "Find nearby alternatives",
            key=f"find_sensor_stations_{selected_location['id']}",
        ):
            with st.spinner("Checking station sensor inventories…"):
                try:
                    st.session_state["sensor_station_candidates"] = (
                        find_sensor_compatible_locations(
                            available_locations,
                            selected_location,
                            max_candidates=40,
                            radius_km=50,
                        )
                    )
                    st.session_state["sensor_station_search_for"] = selected_location["id"]
                except Exception as station_error:
                    st.error("Could not search alternative station inventories.")
                    st.caption(str(station_error)[:250])

        if st.session_state.get("sensor_station_search_for") == selected_location["id"]:
            candidates = st.session_state.get("sensor_station_candidates", [])
            if not candidates:
                st.info(
                    "No nearby alternatives were found within 50 km in the recent station list. "
                    "The current station remains selected."
                )
            else:
                st.write("Nearby station inventory — closest and sensor-richer stations are prioritised")
                st.dataframe(
                    [
                        {
                            "Station": item.get("name", f"Station {item['id']}"),
                            "Locality": item.get("locality", ""),
                            "Distance (km)": item.get("distance_km"),
                            "Pollutants": ", ".join(item.get("pollutants", [])) or "Unknown",
                            "Sensors": item.get("sensor_count", 0),
                            "Inventory gate": (
                                "Sensor inventory looks promising (hourly coverage not yet checked)"
                                if item.get("inventory_eligible")
                                else "Insufficient pollutant sensor types"
                            ),
                            "Metadata issue": item.get("metadata_error") or "",
                        }
                        for item in candidates
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
                station_choices = {
                    (
                        (item.get("name") or ("Station " + str(item["id"])))
                        + " — "
                        + (item.get("locality") or item.get("city") or "Same city")
                        + " (ID " + str(item["id"]) + ")"
                    ): item
                    for item in candidates
                }
                if station_choices:
                    chosen_station_label = st.selectbox(
                        "Alternative monitoring station",
                        list(station_choices.keys()),
                        key=f"sensor_alternative_choice_{selected_location['id']}",
                    )
                    target_label = next(
                        (
                            label for label, item in location_options.items()
                            if item.get("id") == station_choices[chosen_station_label].get("id")
                        ),
                        None,
                    )
                    if target_label is not None:
                        st.button(
                            "Use this monitoring station",
                            key=f"use_sensor_alternative_{selected_location['id']}",
                            on_click=_set_monitoring_station,
                            args=(target_label,),
                        )
                    else:
                        st.info(
                            "This station is no longer in the current recent-station list. "
                            "Refresh the app and search again."
                        )

        st.caption(
            "Inventory screening only: a promising sensor list does not guarantee recent hourly data. "
            "Run the research coverage check after selecting a station. The main AQI above is unchanged."
        )
    with st.expander("2 · Research validation: hourly coverage & AQI methodology", expanded=False):
        st.caption(
            "Optional validation fetches the selected station's hourly OpenAQ data. "
            "It does not change the existing live reading or forecast."
        )
        if st.button(
            "Check averaging windows and coverage",
            key=f"check_cpcb_coverage_{selected_location['id']}",
        ):
            with st.spinner("Checking recent hourly measurements…"):
                try:
                    coverage_result = get_cpcb_averaged_air_quality(
                        selected_location["id"],
                        selected_location,
                    )
                except Exception as coverage_error:
                    st.error("Could not validate time-averaged coverage.")
                    st.caption(str(coverage_error)[:300])
                else:
                    averaged_result = estimate_cpcb_style_aqi(
                        coverage_result.get("averages", {})
                    )
                    subindices = averaged_result.get("subindices", {}) or {}
                    dominant_pollutant = (
                        max(subindices, key=subindices.get) if subindices else None
                    )

                    if coverage_result.get("eligible") and averaged_result.get("aqi") is not None:
                        st.success(
                            "Hourly coverage passed for a multi-pollutant, CPCB-style estimate. "
                            "This is an OpenAQ-derived research estimate, not an official CPCB reading."
                        )
                        st.metric(
                            "Rolling time-averaged AQI estimate",
                            int(round(averaged_result["aqi"])),
                        )
                        if dominant_pollutant:
                            st.caption(
                                f"Highest contributing pollutant: {dominant_pollutant.upper()} "
                                f"(sub-index {subindices[dominant_pollutant]:.1f})."
                            )
                        st.info(
                            "This research estimate uses validated rolling 24-hour averages "
                            "(and the latest complete 8-hour averages for CO/O₃). The main "
                            "index above uses the station's latest available snapshot, so "
                            "the two values have different time windows and are not directly comparable."
                        )
                    else:
                        st.warning(
                            "There is not enough verified multi-pollutant hourly coverage "
                            "to report an overall time-averaged AQI. The main dashboard index "
                            "is unchanged."
                        )
                        if subindices:
                            st.write("Available pollutant sub-indices — not an overall AQI")
                            st.dataframe(
                                [
                                    {
                                        "Pollutant": pollutant.upper(),
                                        "Averaging window": coverage_result["coverage"].get(pollutant, {}).get("averaging_period"),
                                        "Sub-index": value,
                                    }
                                    for pollutant, value in sorted(
                                        subindices.items(), key=lambda item: item[1], reverse=True
                                    )
                                ],
                                hide_index=True,
                                use_container_width=True,
                            )
                            st.caption(
                                "A single pollutant sub-index (for example, PM2.5) must not "
                                "be presented as the station's overall AQI."
                            )

                    st.write("Verified pollutant coverage")
                    st.dataframe(
                        [
                            {
                                "Pollutant": pollutant.upper(),
                                "Averaging window": metadata.get("averaging_period"),
                                "Valid hours": metadata.get("valid_hours_in_24h"),
                                "Required": metadata.get("required_hours_in_24h"),
                                "Coverage": "Pass" if metadata.get("coverage_sufficient") else "Insufficient",
                                "Average": coverage_result.get("averages", {}).get(pollutant),
                                "AQI sub-index": subindices.get(pollutant),
                                "Contribution": (
                                    "Highest" if pollutant == dominant_pollutant else ""
                                ),
                                "Reason if rejected": coverage_result.get("rejected_pollutants", {}).get(pollutant) or "",
                            }
                            for pollutant, metadata in coverage_result["coverage"].items()
                        ],
                        hide_index=True,
                        use_container_width=True,
                    )
                    with st.expander("Detailed sensor and API diagnostics"):
                        st.json({
                            pollutant: {
                                **metadata,
                                "average": coverage_result["averages"].get(pollutant),
                                "rejection": coverage_result["rejected_pollutants"].get(pollutant),
                                "sensor_diagnostics": coverage_result.get("sensor_diagnostics", {}).get(pollutant, {}),
                            }
                            for pollutant, metadata in coverage_result["coverage"].items()
                        })
                    if coverage_result.get("source_errors"):
                        st.caption(
                            "Some sensor requests failed: "
                            + "; ".join(
                                f"{key}: {value}"
                                for key, value in coverage_result["source_errors"].items()
                            )
                        )







    st.caption(
        "Research forecast only: this separate model has not yet been "
        "validated against subsequent measurements from the selected live "
        "station. The displayed AQI is an estimate, not an official CPCB value."
    )

    st.markdown("### Latest Pollutant Measurements")

    st.caption(

        "Measurements reported by the selected monitoring station."

    )



    pollutant_columns = st.columns(6)



    pollutant_specs = [

        ("PM2.5", "pm25", "µg/m³"),

        ("PM10", "pm10", "µg/m³"),

        ("NO₂", "no2", "µg/m³"),

        ("SO₂", "so2", "µg/m³"),

        ("CO", "co", "mg/m³"),

        ("O₃", "o3", "µg/m³"),

    ]



    for col, (label, key, unit) in zip(

        pollutant_columns,

        pollutant_specs,

    ):

        value = pollutants.get(key)



        with col:

            st.metric(

                label,

                (

                    f"{value:.2f}"

                    if value is not None

                    else "—"

                ),

                help=unit,

            )



    st.divider()



    st.markdown("### AQI Pollutant Contributions")

    st.caption(

        "Estimated CPCB-style pollutant sub-indices. "

        "The highest available sub-index determines the displayed estimated AQI."

    )



    subindices = live["subindices"]



    if subindices:

        subindex_df = pd.DataFrame(

            {

                "Pollutant": [key.upper() for key in subindices],

                "Estimated Sub-index": [

                    round(value, 1)

                    for value in subindices.values()

                ],

            }

        )



        st.dataframe(

            subindex_df,

            use_container_width=True,

            hide_index=True,

        )

    else:

        st.info("No pollutant sub-indices available.")



    st.divider()



    st.markdown("### AirAware Insight")



    if current_aqi is not None:



        if current_aqi <= 50:

            insight = "Air quality is Good."

            guidance = (

                "Air pollution levels are low. "

                "Normal outdoor activities can continue."

            )

        elif current_aqi <= 100:

            insight = "Air quality is Satisfactory."

            guidance = (

                "Air quality is generally acceptable. "

                "Most people can continue normal outdoor activities."

            )

        elif current_aqi <= 200:

            insight = "Air quality is Moderate."

            guidance = (

                "Air quality may be less comfortable for some people. "

                "Consider reducing prolonged outdoor activity if you notice discomfort."

            )

        elif current_aqi <= 300:

            insight = "Air quality is Poor."

            guidance = (

                "Pollution levels are high. Consider reducing prolonged outdoor activity, "

                "particularly if you are sensitive to air pollution."

            )

        elif current_aqi <= 400:

            insight = "Air quality is Very Poor."

            guidance = (

                "Pollution levels are very high. Consider limiting prolonged outdoor exposure "

                "and checking air-quality conditions before extended outdoor activity."

            )

        else:

            insight = "Air quality is Severe."

            guidance = (

                "Pollution levels are extremely high. Consider avoiding prolonged outdoor "

                "exposure and closely monitoring local air-quality conditions."

            )



        insight_html = textwrap.dedent(f"""
<div class="aa-insight">
<strong>{insight}</strong><br><br>
{guidance}
</div>
""").strip()

        st.markdown(
            insight_html,
            unsafe_allow_html=True,
        )



        if tomorrow_prediction is not None:

            change = tomorrow_prediction - current_aqi

            tomorrow_category = get_aqi_category(tomorrow_prediction)



            if change < -5:

                outlook = (

                    f"AirAware forecasts AQI to decrease from "

                    f"<strong>{current_aqi:.0f} → {tomorrow_prediction:.0f}</strong> tomorrow. "

                    f"Air quality is expected to be <strong>{tomorrow_category}</strong>."

                )

            elif change > 5:

                outlook = (

                    f"AirAware forecasts AQI to increase from "

                    f"<strong>{current_aqi:.0f} → {tomorrow_prediction:.0f}</strong> tomorrow. "

                    f"Air quality is expected to remain <strong>{tomorrow_category}</strong>."

                )

            else:

                outlook = (

                    f"AirAware forecasts AQI to remain broadly similar at around "

                    f"<strong>{tomorrow_prediction:.0f}</strong> tomorrow, with air quality "

                    f"expected to be <strong>{tomorrow_category}</strong>."

                )



            outlook_html = textwrap.dedent(f"""
<div class="aa-note" style="margin-top:14px;">
<strong>Tomorrow's outlook:</strong> {outlook}
</div>
""").strip()

            st.markdown(
                outlook_html,
                unsafe_allow_html=True,
            )



        _plain = summarize_air(
            current_aqi,
            age_hours=live.get("age_hours"),
            subindices=live_subindices,
            basis="hourly" if hourly_aqi is not None else "snapshot",
        )
        _driver = (
            f" Main driver: {_plain['main_pollutant']}."
            if _plain["main_pollutant"] else ""
        )
        st.caption(f"{_plain['trust_line']}{_driver}")
    else:

        st.info(

            "Air quality insight is unavailable because a current AQI estimate "

            "could not be calculated."

        )



    st.divider()

    with st.expander("How reliable is the forecast? Historical evidence for the city model"):
        import importlib

        import forecast_showcase

        importlib.reload(forecast_showcase)
        forecast_showcase.render(show_title=False)

    st.divider()

    st.markdown("### Data & Research Note")

    research_note_html = textwrap.dedent("""
<div class="aa-note">
<strong>Data source:</strong> OpenAQ monitoring data.<br><br>
<strong>Forecast:</strong> Station-level forecasts are shown only after a model has
been trained and prospectively validated on station-specific time series. The legacy
city-level model is not presented as a station forecast.<br><br>
<strong>Important limitation:</strong> Official CPCB AQI uses prescribed
averaging periods and sufficient observations. AirAware's current live estimate
is therefore labelled an <strong>estimated CPCB-style AQI</strong>.
Current monitoring data may also be delayed.
</div>
""").strip()

    st.markdown(
        research_note_html,
        unsafe_allow_html=True,
    )





# ==========================================================

# HISTORICAL RESEARCH

# ==========================================================



elif page == "Historical Research":

    try:

        with st.spinner("Loading historical forecasting model..."):

            historical_model = load_historical_model()

    except Exception as error:

        st.error("The historical forecasting model could not be loaded.")

        st.code(str(error))

        st.stop()




    st.markdown(

        '<div class="aa-section-title"><h2>Historical Research</h2></div>',

        unsafe_allow_html=True,

    )

    st.markdown(

        '<div class="aa-section-subtitle">Explore the historical Indian air-quality dataset and next-day AQI forecasting model.</div>',

        unsafe_allow_html=True,

    )



    st.markdown(

        '<div class="aa-note">Historical research mode · 2015–2020 dataset. '
        'Dates up to 2019-05-24 were used to train the model, so forecast errors on those dates are optimistic. '
        'For the honest out-of-sample test, see the evidence panel on Latest Air.</div>',

        unsafe_allow_html=True,

    )



    col1, col2 = st.columns(2)



    with col1:

        cities = sorted(df["City"].unique())



        city = st.selectbox(

            "📍 Select city",

            cities,

        )



    city_data = df[df["City"] == city]



    with col2:

        dates = sorted(

            city_data["Date"].dt.date.unique()

        )



        date = st.selectbox(

            "📅 Select date",

            dates,

        )



    selected_rows = city_data[

        city_data["Date"].dt.date == date

    ]



    if selected_rows.empty:

        st.warning("No data available for this date.")

        st.stop()



    selected = selected_rows.iloc[0]



    features = [

        "City",

        "PM2.5",

        "PM10",

        "NO2",

        "CO",

        "SO2",

        "O3",

        "AQI",

        "Previous_Day_AQI",

        "AQI_3Day_Avg",

        "AQI_Change",

        "Day",

        "Month",

        "DayOfWeek",

    ]



    prediction = float(

        historical_model.predict(

            pd.DataFrame([selected[features]])

        )[0]

    )



    next_date = pd.Timestamp(date) + pd.Timedelta(days=1)



    actual_row = city_data[

        city_data["Date"] == next_date

    ]



    actual_next_day = None



    if not actual_row.empty:

        actual_next_day = safe_float(

            actual_row.iloc[0]["AQI"]

        )



    prediction_error = None



    if actual_next_day is not None:

        prediction_error = abs(

            prediction - actual_next_day

        )



    st.markdown("### Air Quality Overview")



    c1, c2, c3, c4 = st.columns(4)



    with c1:

        st.metric(

            "Today's AQI",

            f"{selected['AQI']:.0f}",

        )

        st.caption(

            historical_aqi_category(selected["AQI"])

        )



    with c2:

        st.metric(

            "Predicted Tomorrow",

            f"{prediction:.0f}",

        )

        st.caption(

            historical_aqi_category(prediction)

        )



    with c3:

        st.metric(

            "AQI Change",

            f"{selected['AQI_Change']:+.0f}",

        )



    with c4:

        st.metric(

            "Actual Tomorrow",

            (

                f"{actual_next_day:.0f}"

                if actual_next_day is not None

                else "—"

            ),

        )



    st.markdown("### Forecast Evaluation")



    if actual_next_day is not None:

        st.success(

            f"AirAware predicted **{prediction:.0f} AQI**. "

            f"The actual next-day AQI was **{actual_next_day:.0f} AQI**. "

            f"Prediction error: **{prediction_error:.1f} AQI points**."

        )

    else:

        st.info(

            "Historical next-day AQI is not available for this date."

        )



    st.markdown("### Pollution Indicators")



    c1, c2, c3 = st.columns(3)



    with c1:

        st.metric("PM2.5", f"{selected['PM2.5']:.2f}")



    with c2:

        st.metric("PM10", f"{selected['PM10']:.2f}")



    with c3:

        st.metric("NO₂", f"{selected['NO2']:.2f}")



    c4, c5, c6 = st.columns(3)



    with c4:

        st.metric("CO", f"{selected['CO']:.2f}")



    with c5:

        st.metric("SO₂", f"{selected['SO2']:.2f}")



    with c6:

        st.metric("O₃", f"{selected['O3']:.2f}")



    st.markdown("### Recent AQI Trend")



    history = (

        city_data[

            city_data["Date"] <= pd.Timestamp(date)

        ]

        .tail(7)[["Date", "AQI"]]

        .set_index("Date")

    )



    st.line_chart(history)





# ==========================================================

# MODEL PERFORMANCE

# ==========================================================



elif page == "Model Performance":



    st.markdown(

        '<div class="aa-section-title"><h2>Model Performance</h2></div>',

        unsafe_allow_html=True,

    )

    import json as _json
    try:
        _acc = _json.loads((Path(__file__).parent / "reports" / "forecast_accuracy.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _acc = None
    if _acc is not None:
        st.subheader("Live accuracy scoreboard (experimental)")
        if _acc.get("scored"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Forecasts scored", _acc["scored"])
            c2.metric("Model error (MAE)", _acc["model_mae"])
            c3.metric("Persistence error (MAE)", _acc["persistence_mae"])
            c4.metric("Model closer than persistence", f"{_acc['model_beats_persistence_pct']}%")
            st.caption(f"{_acc['stations_scored']} stations, targets {_acc['first_target'][:10]} to {_acc['last_target'][:10]}. " + _acc["note"])
        else:
            st.info(f"{_acc['logged_total']} live forecasts logged, {_acc['pending']} waiting for their target hour "
                    "to appear in sensor data. Scores appear here once they do. " + _acc["note"])

    st.markdown(

        '<div class="aa-section-subtitle">Evaluation of the historical next-day AQI forecasting model.</div>',

        unsafe_allow_html=True,

    )



    c1, c2, c3 = st.columns(3)



    with c1:

        st.metric("Model", "Random Forest")



    with c2:

        st.metric("Chronological test MAE", "16.41")



    with c3:

        st.metric("Chronological test R²", "0.890")



    st.warning(
        "The model now checked into this branch was retrained from the "
        "checksum-verified raw dataset with pollutant medians fitted on "
        "training rows only. The previous artifact scored 11.39 MAE and "
        "0.938 R², but its original training cutoff was undocumented, so "
        "that stronger score was not accepted as reliable out-of-sample evidence."
    )



    st.markdown("### What the Metrics Mean")



    model_metrics_html = textwrap.dedent("""
<div class="aa-note">
<strong>Chronological test MAE — 16.41 AQI points</strong><br>
The freshly trained model's average absolute error was 16.41 AQI points on 8,220 held-out observations.<br><br>

<strong>Chronological test R² — 0.890</strong><br>
This describes variation explained relative to a constant-mean predictor. It is not a percentage accuracy score.<br><br>

<strong>Persistence baseline MAE — 18.81 AQI points</strong><br>
Predicting that tomorrow's AQI equals today's AQI produced a higher average absolute error on the same held-out rows. The model's MAE was about 12.8% lower.<br><br>

<strong>Three-day mean baseline MAE — 22.70 AQI points</strong><br>
A mean of the previous three consecutive daily AQI observations performed worse than persistence on this test window.<br><br>

The training set contained 14,232 observations. The last training feature date was 2019-05-24 and the first test feature date was 2019-05-26. Pollutant missing values are imputed using medians learned only from the training period. Performance still varies by city and the result applies to this historical dataset, not current air quality.
</div>
""").strip()

    st.markdown(
        model_metrics_html,
        unsafe_allow_html=True,
    )



    st.markdown("### Generalization to Unseen Cities")

    st.warning(
        "A separate deterministic city-held-out experiment tested 6 cities "
        "that were excluded from training (4,508 observations). The city-aware "
        "Random Forest achieved MAE 28.25 AQI points; a city-agnostic variant "
        "achieved MAE 24.64; the persistence baseline achieved MAE 22.19. "
        "Neither Random Forest beat persistence on this unseen-city split. "
        "The current model is therefore not established as reliable for "
        "cities absent from its training data. This test is distinct from "
        "the chronological holdout above."
    )

    st.markdown("### Live Forecast Model — Historical Proxy Evaluation")

    st.info(
        "The compact live-model pipeline achieved MAE 16.96 AQI points and "
        "R² 0.877 on the chronological historical city-day test set. "
        "Persistence MAE was 18.81 and the three-day mean baseline MAE was "
        "22.70. The deployed artifact is 36.4 MiB. These results do not "
        "validate predictions against future measurements from a live station."
    )

    st.markdown("### Model Inputs")



    feature_list = [

        "City",

        "PM2.5",

        "PM10",

        "NO2",

        "CO",

        "SO2",

        "O3",

        "AQI",

        "Previous_Day_AQI",

        "AQI_3Day_Avg",

        "AQI_Change",

        "Day",

        "Month",

        "DayOfWeek",

    ]



    st.dataframe(

        pd.DataFrame({"Feature": feature_list}),

        use_container_width=True,

        hide_index=True,

    )



    st.markdown("### Research Limitations")



    st.warning(

        """

        AirAware is currently a research prototype.



        The historical forecasting model was trained using Indian city-level

        air-quality observations.



        The latest-monitoring pipeline uses OpenAQ station measurements.

        These measurements may be delayed and are not necessarily equivalent

        to the averaging periods used for official CPCB AQI.



        Therefore AirAware should be viewed as an experimental forecasting

        and environmental information system rather than an official

        government AQI service.

        """

    )





# ==========================================================

# FOOTER

# ==========================================================



st.divider()



st.caption(

    "AirAware India • ML + Environmental Data Research Prototype"

)
