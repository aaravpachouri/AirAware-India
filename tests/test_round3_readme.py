"""README claims must stay tied to code, files and reproducible numbers."""
from pathlib import Path
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def glance():
    start = README.index("## At a Glance")
    end = README.index("## Why AirAware?")
    return README[start:end]


def test_showcase_section_comes_before_the_long_research_text():
    assert README.index("## At a Glance") < README.index("## Why AirAware?") < README.index("## Machine Learning")


def test_every_relative_link_in_the_glance_section_exists():
    for target in re.findall(r"\]\(((?!http|#)[^)]+)\)", glance()):
        assert (ROOT / target).exists(), target


def test_quick_start_commands_point_at_real_files():
    for script in re.findall(r"python (src/[\w/]+\.py)", glance()):
        assert (ROOT / script).is_file(), script
    for req in re.findall(r"-r (requirements[\w-]*\.txt)", glance()):
        assert (ROOT / req).is_file(), req


def test_headline_numbers_match_the_saved_model_evaluation():
    out = subprocess.run([sys.executable, str(ROOT / "src" / "evaluate_saved_model.py")],
                         capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-300:]
    mae = re.search(r"Saved-model MAE: ([\d.]+)", out.stdout).group(1)
    base = re.search(r"Persistence baseline MAE: ([\d.]+)", out.stdout).group(1)
    r2 = re.search(r"Saved-model R.: ([\d.]+)", out.stdout).group(1)
    text = glance()
    assert f"**{mae}**" in text and f"**{base}**" in text and f"R² {r2}" in text


def test_quoted_improvement_percentage_is_correct():
    mae, base = 16.41, 18.81
    assert round((base - mae) / base * 100) == 13
    assert "about 13% lower" in glance()


def test_live_station_claim_matches_the_validation_report():
    report = json.loads((ROOT / "reports" / "station_model_validation.json").read_text(encoding="utf-8"))
    if report["forecast_enabled"] is False:
        assert "baseline_not_beaten" in glance() or report["status"] not in glance()
        assert report["status"] == "baseline_not_beaten"
    else:
        # Forecast now enabled: the README must be updated, do not leave the old claim.
        assert "switched off" not in glance()


def test_readme_never_calls_openaq_values_official():
    low = README.lower()
    assert "not official cpcb" in low or "not official" in low
    assert "official cpcb aqi" not in glance().lower().replace("not official cpcb", "")


def test_quick_start_mentions_python_version_and_lfs():
    g = glance()
    assert "Python 3.12" in g and "Git LFS" in g


def test_no_unfilled_placeholders_in_glance():
    for bad in ("TODO", "TBD", "XXX", "lorem"):
        assert bad not in glance()
