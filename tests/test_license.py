from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_mit_license_file_names_the_author_and_year():
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License")
    assert "Copyright (c) 2026 Aarav Pachouri" in text
    assert "WITHOUT WARRANTY OF ANY KIND" in text


def test_readme_links_the_license_and_no_longer_says_none_declared():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "[MIT License](LICENSE)" in readme
    assert "No repository license is currently declared" not in readme
