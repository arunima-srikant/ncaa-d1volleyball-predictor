"""The browser engine (docs/rally.js) must agree with the Python engine."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from vbpredict.rally import Engine, Rules, posterior, rally_loglik

DOCS = Path(__file__).resolve().parents[1] / "docs"
RULES = Rules(serve_effect=-0.31, spread=0.1)
CASES = [
    (0.7, [(1, 1), (0, 0), (1, 0)], dict(sa=1, sb=1, a=12, b=10, serving=1, first=0)),
    (0.35, [], dict(sa=0, sb=0, a=0, b=0, serving=0, first=0)),
    (0.55, [(1, 1)] * 5 + [(0, 1)] * 8, dict(sa=2, sb=2, a=11, b=9, serving=0, first=1)),
    (0.9, [(0, 0)] * 10, dict(sa=2, sb=1, a=24, b=24, serving=1, first=1)),
]


def python_answers():
    eng = Engine(RULES)
    out = []
    for p0, hist, st in CASES:
        dial = eng.dial_for(p0)
        if hist:
            won = np.array([h[0] for h in hist], bool)
            srv = np.array([h[1] for h in hist], bool)
            ll = rally_loglik(eng.grid, won, srv, RULES).sum(axis=1, keepdims=True)
        else:
            ll = np.zeros((len(eng.grid), 1))
        w = posterior(eng.grid, dial, RULES.spread, ll)[:, 0]
        mw = eng.match_win(**st)[:, 0]
        sw = eng.set_win(st["sa"], st["sb"], st["a"], st["b"], st["serving"])[:, 0]
        out.append({"dial": dial, "match": float((w * mw).sum()), "set": float((w * sw).sum())})
    return out


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_browser_engine_matches_python(tmp_path):
    cases = [{"p0": p0, "hist": [{"won": bool(h[0]), "serving": bool(h[1])} for h in hist], "state": st}
             for p0, hist, st in CASES]
    script = tmp_path / "run.js"
    script.write_text(
        "const R = require(process.argv[2]);\n"
        "const input = JSON.parse(process.argv[3]);\n"
        "const e = R.createEngine(input.rules);\n"
        "console.log(JSON.stringify(input.cases.map(c => { const d = e.dialFor(c.p0);"
        " const r = e.probabilities(d, c.hist, c.state); return { dial: d, match: r.match, set: r.set }; })));\n")
    run = subprocess.run(["node", str(script), str(DOCS / "rally.js"), json.dumps({"rules": RULES.to_dict(), "cases": cases})],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    got = json.loads(run.stdout)
    for g, want in zip(got, python_answers()):
        assert g["dial"] == pytest.approx(want["dial"], abs=1e-9)
        assert g["match"] == pytest.approx(want["match"], abs=1e-9)
        assert g["set"] == pytest.approx(want["set"], abs=1e-9)
