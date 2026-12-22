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
