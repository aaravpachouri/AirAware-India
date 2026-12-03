import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import weather_inputs as wi  # noqa: E402


def _cols(n=96):
    c = {}
    for ld in wi.LEADS:
        for v in wi.VARS:
            c[wi._col(v, ld)] = [float(i % 10) for i in range(n)]
        c[wi._col("wind_u", ld)] = [1.0] * n
        c[wi._col("wind_v", ld)] = [-1.0] * n
    return c


def test_weather_table_columns_and_lead_shift():
    t = wi.weather_table(_cols(), 2)
    assert list(t.columns) == list(wi.WEATHER_FEATURES)
    # target window sits horizon*8 blocks after the issue block, so the tail has no data yet
    assert t["w_wind"].iloc[-1:].isna().all()
    assert t["w_u"].dropna().eq(1.0).all()


def test_weather_table_missing_series_gives_nan_not_error():
    t = wi.weather_table({}, 3)
    assert t.isna().all().all()


def test_cell_key_is_stable():
    assert wi.cell_of(28.563, 77.187) == (28.5, 77.0)
    assert wi.cell_key((28.5, 77.0)) == "28.50,77.00"


def test_climatology_fallback_is_best_guess_and_fades():
    import monthly_station_forecast as m
    near = m._climatology_blend(400, 12, 1)
    far = m._climatology_blend(400, 12, 30)
    assert far < near < 400
    assert math.isfinite(far)
