"""Checks that the GitHub Pages front end agrees with the API and deployment files."""
import re
from pathlib import Path

from vbpredict.api import DEFAULT_CORS_ORIGINS

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"


def test_pages_files_exist_and_are_linked():
    html = (DOCS / "index.html").read_text()
    assert 'href="style.css"' in html and 'src="app.js"' in html
    assert (DOCS / "style.css").is_file() and (DOCS / "app.js").is_file()
    assert (DOCS / ".nojekyll").is_file()  # serve the files as they are


def test_front_end_points_at_the_deployed_service():
    service = re.search(r"name:\s*(\S+)", (ROOT / "render.yaml").read_text()).group(1)
    js = (DOCS / "app.js").read_text()
    assert f"https://{service}.onrender.com" in js


def test_api_override_only_works_on_localhost():
    js = (DOCS / "app.js").read_text()
    assert 'LOCAL && new URLSearchParams' in js


def test_api_allows_the_pages_origin_the_site_is_served_from():
    pages_origin = "https://arunima-srikant.github.io"
    assert pages_origin in DEFAULT_CORS_ORIGINS
    assert pages_origin in (ROOT / "render.yaml").read_text()


def test_front_end_shows_the_head_to_head_record():
    js = (DOCS / "app.js").read_text()
    assert "head_to_head" in js and 'id="h2h"' in (DOCS / "index.html").read_text()


def test_monitor_page_is_linked_and_reads_the_exported_data():
    html = (DOCS / "monitor.html").read_text()
    assert 'href="style.css"' in html and 'src="monitor.js"' in html
    assert 'href="monitor.html"' in (DOCS / "index.html").read_text()
    assert 'href="index.html"' in html
    js = (DOCS / "monitor.js").read_text()
    assert "data/${name}" in js and '"summary.json"' in js and '"replay.json"' in js


def test_exported_monitoring_data_is_committed_and_consistent():
    import json
    summary = json.loads((DOCS / "data" / "summary.json").read_text())
    replay = json.loads((DOCS / "data" / "replay.json").read_text())
    assert set(summary["models"]) == {"logreg", "xgboost"}
    assert replay["season"] == summary["seasons"][-1]
    assert len(replay["rows"]) == summary["models"]["logreg"]["by_season"][replay["season"]]["n"]


def test_pages_explain_the_models_and_terms_in_plain_language():
    index = (DOCS / "index.html").read_text()
    assert 'id="why-two"' in index and 'id="compare"' in index and 'class="glossary"' in index
    assert "compareText" in (DOCS / "app.js").read_text()
    monitor = (DOCS / "monitor.html").read_text()
    assert "How to read this page" in monitor and 'href="index.html#why-two"' in monitor


def test_simulator_page_is_linked_from_every_page_and_calls_the_api():
    html = (DOCS / "simulator.html").read_text()
    assert 'href="style.css"' in html and 'src="simulator.js"' in html
    for page in ("index.html", "monitor.html", "simulator.html"):
        assert 'href="simulator.html"' in (DOCS / page).read_text()
    js = (DOCS / "simulator.js").read_text()
    assert '"/simulate"' in js and '"/team-info"' in js and "LOCAL && new URLSearchParams" in js
    service = re.search(r"name:\s*(\S+)", (ROOT / "render.yaml").read_text()).group(1)
    assert f"https://{service}.onrender.com" in js


def test_simulator_copy_matches_the_engine_settings():
    from vbpredict.simulate import MAX_BRACKET_TEAMS, MAX_ROUND_ROBIN_TEAMS, REPLICATES, SIMS_PER_REPLICATE
    html = (DOCS / "simulator.html").read_text()
    assert f"{REPLICATES * SIMS_PER_REPLICATE:,}" in html
    assert f"{REPLICATES} different" in html and f"{SIMS_PER_REPLICATE} times" in html
    js = (DOCS / "simulator.js").read_text()
    assert f"round_robin: [3, {MAX_ROUND_ROBIN_TEAMS}]" in js and f"bracket: [2, {MAX_BRACKET_TEAMS}]" in js


def test_tournament_page_is_linked_and_reads_the_exported_replay():
    html = (DOCS / "tournament.html").read_text()
    assert 'href="style.css"' in html and 'src="tournament.js"' in html
    for page in ("index.html", "monitor.html", "simulator.html", "tournament.html"):
        assert 'href="tournament.html"' in (DOCS / page).read_text()
    assert "data/tournaments.json" in (DOCS / "tournament.js").read_text()


def test_exported_tournament_replay_is_consistent_when_present():
    import json
    import pytest
    path = DOCS / "data" / "tournaments.json"
    if not path.is_file():
        pytest.skip("run python -m vbpredict.tournament and export to create it")
    data = json.loads(path.read_text())
    assert data["seasons"] and data["summary"]["matches"] > 0
    for s in data["seasons"]:
        assert len(s["slots"]) == 64 and len(s["matches"]) == 63
        assert s["rounds_won"][s["champion"]] == 6
        total = sum(t["p"] for t in (v[-1] for v in s["simulation"]["blend"].values()))
        assert abs(total - 1.0) < 1e-6


def test_styles_page_is_linked_and_reads_the_exported_data():
    html = (DOCS / "styles.html").read_text()
    assert 'href="style.css"' in html and 'src="styles.js"' in html
    for page in ("index.html", "monitor.html", "simulator.html", "tournament.html", "styles.html"):
        assert 'href="styles.html"' in (DOCS / page).read_text()
    assert "data/styles.json" in (DOCS / "styles.js").read_text()
    for word in ("ace", "dig", "block", "rally", "kill"):  # the page must explain its volleyball words
        assert word in html.lower()
    assert 'id="styles-line"' in (DOCS / "index.html").read_text()
    assert 'id="style-select"' in (DOCS / "simulator.html").read_text()


def test_tracker_page_loads_its_engine_and_data_and_explains_scoring():
    html = (DOCS / "tracker.html").read_text()
    assert html.index("rally.js") < html.index("tracker.js") and html.index("court.js") < html.index("tracker.js")
    js = (DOCS / "tracker.js").read_text()
    assert "data/rally.json" in js and "data/replays.json" in js
    for page in ("index.html", "monitor.html", "simulator.html", "styles.html", "tournament.html", "tracker.html"):
        assert 'href="tracker.html"' in (DOCS / page).read_text()
    for phrase in ("win by at least 2", "first team to win 3 sets", "side-out", "15 points"):
        assert phrase in html
    ids = set(__import__("re").findall(r'\$\("([a-z0-9-]+)"\)', js))
    present = set(__import__("re").findall(r'id="([a-z0-9-]+)"', html))
    ids = {i for i in ids if not i.startswith('court-')}  # drawn by the script itself
    assert ids <= present, ids - present
