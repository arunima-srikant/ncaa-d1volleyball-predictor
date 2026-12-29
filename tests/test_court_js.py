"""The court animation (docs/court.js) turns touches into ball movements; check the rules it follows."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def run(cases, tmp_path):
    script = (
        "const C = require(process.argv[2]);\n"
        "const cases = JSON.parse(process.argv[3]);\n"
        "console.log(JSON.stringify(cases.map(t => C.beatsFor(t, ['Ann Lee','Bo Chu','Cy Dunn'], ['A team','B team'], 3))));\n")
    path = tmp_path / "run.js"
    path.write_text(script)
    out = subprocess.run(["node", str(path), str(DOCS / "court.js"), json.dumps(cases)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_each_kind_of_ending_lands_where_it_should(tmp_path):
    ace, kill, serve_err, attack_err, block, dig_err = run([
        [[0, 0, 0], [0, 7, 0]],
        [[0, 0, 0], [1, 1, 1], [1, 2, 2], [1, 3, 1], [1, 6, 1]],
        [[0, 0, 0], [0, 8, 0]],
        [[0, 0, 0], [1, 1, 1], [1, 2, 2], [1, 3, 1], [1, 9, 1]],
        [[0, 0, 0], [1, 1, 1], [1, 3, 1], [0, 5, 2], [0, 15, 2]],
        [[0, 0, 0], [1, 1, 1], [1, 13, 1]],
    ], tmp_path)
    assert ace["scorer"] == 0 and ace["beats"][-1]["to"]["side"] == 1 and ace["beats"][-1]["kind"] == "land"
    assert kill["scorer"] == 1 and kill["beats"][-1]["to"]["side"] == 0  # the ball lands on the loser's floor
    assert serve_err["scorer"] == 1 and serve_err["beats"][-1]["kind"] in ("net", "out")
    assert attack_err["scorer"] == 0 and attack_err["beats"][-1]["kind"] in ("net", "out")
    assert block["scorer"] == 0 and block["beats"][-1]["to"]["side"] == 1 and block["beats"][-2]["code"] == 5
    assert dig_err["scorer"] == 0 and dig_err["beats"][-1]["to"]["side"] == 1  # a mistake drops the ball on the actor's own floor


def test_every_touch_before_the_ending_is_shown_and_names_are_shortened(tmp_path):
    (kill,) = run([[[0, 0, 0], [1, 1, 1], [1, 2, 2], [1, 3, 1], [1, 6, 1]]], tmp_path)
    assert [b["code"] for b in kill["beats"]] == [0, 1, 2, 3, 6]
    assert kill["beats"][0]["text"] == "A team serves (Lee)"
    assert all(b["marker"] for b in kill["beats"][:4]) and not kill["beats"][-1]["marker"]
    assert "Chu" in kill["beats"][3]["text"] and kill["summary"].startswith("Kill: Chu")
