import pytest
from vbpredict.explain import GROUPS
from fastapi.testclient import TestClient

from vbpredict.api import DEFAULT_CORS_ORIGINS, create_app
from vbpredict.export import BUNDLE_FILES, export_bundle
from vbpredict.predictor import Predictor

from test_predictor import predictor  # noqa: F401  (fixture)


@pytest.fixture(scope="module")
def client(predictor):  # noqa: F811
    with TestClient(create_app(predictor)) as c:
        yield c


def test_health_and_teams(client, predictor):  # noqa: F811
    assert client.get("/health").json() == {"status": "ok", "teams": len(predictor.teams)}
    assert client.get("/teams").json()["teams"] == predictor.teams


def test_model_info_reports_provenance_and_validation_scores(client):
    info = client.get("/model-info").json()
    assert info["data"]["commit_sha"] == "x"
    assert info["n_features"] > 0
    assert info["season_context"] and info["trained_on_seasons"] and "feature_options" in info


def test_predict_returns_both_models(client, predictor):  # noqa: F811
    a, b = predictor.teams[0], predictor.teams[4]
    r = client.post("/predict", json={"team": a, "opponent": b, "location": "Neutral"})
    assert r.status_code == 200
    body = r.json()
    assert set(body["models"]) == {"logreg", "xgboost"}
    for m in body["models"].values():
        assert 0 < m["win_probability"] < 1 and m["favorite"] in (a, b)
    direct = predictor.predict(a, b, "Neutral", "logreg").win_probability
    assert body["models"]["logreg"]["win_probability"] == pytest.approx(direct)


def test_predict_reports_head_to_head(client, predictor):  # noqa: F811
    a, b = predictor.teams[0], predictor.teams[4]
    h = client.post("/predict", json={"team": a, "opponent": b}).json()["head_to_head"]
    assert h == predictor.head_to_head(a, b)
    assert h["games"] == h["team_wins"] + h["opponent_wins"]


def test_location_defaults_to_home(client, predictor):  # noqa: F811
    a, b = predictor.teams[0], predictor.teams[4]
    body = client.post("/predict", json={"team": a, "opponent": b}).json()
    assert body["location"] == "Home"


def test_swapping_teams_is_complementary(client, predictor):  # noqa: F811
    a, b = predictor.teams[2], predictor.teams[6]
    p = client.post("/predict", json={"team": a, "opponent": b, "location": "Home"}).json()
    q = client.post("/predict", json={"team": b, "opponent": a, "location": "Away"}).json()
    for m in ("logreg", "xgboost"):
        assert p["models"][m]["win_probability"] == pytest.approx(1 - q["models"][m]["win_probability"])


def test_unknown_team_is_404_with_suggestions(client, predictor):  # noqa: F811
    real = predictor.teams[0]
    r = client.post("/predict", json={"team": real[:-1] + "x", "opponent": predictor.teams[1]})
    assert r.status_code == 404
    assert real in r.json()["detail"]["suggestions"]


@pytest.mark.parametrize("payload", [
    {"team": "A", "opponent": "B", "location": "Mars"},
    {"team": "", "opponent": "B"},
    {"team": "A"},
    {"team": "A", "opponent": "B", "model": "logreg"},  # unknown field
])
def test_bad_requests_are_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_team_playing_itself_is_422(client, predictor):  # noqa: F811
    t = predictor.teams[0]
    assert client.post("/predict", json={"team": t, "opponent": t}).status_code == 422


def test_cors_allows_the_front_end_only(client):
    ok = client.options("/predict", headers={"Origin": DEFAULT_CORS_ORIGINS[0],
                                             "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == DEFAULT_CORS_ORIGINS[0]
    other = client.options("/predict", headers={"Origin": "https://evil.example",
                                                "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in other.headers


def test_export_then_serve_from_the_bundle(tmp_path, monkeypatch, predictor):  # noqa: F811
    """The exported bundle alone is enough to run the API."""
    written = export_bundle(predictor.source_dir, tmp_path / "model")
    assert sorted(p.relative_to(tmp_path / "model").as_posix() for p in written) == sorted(BUNDLE_FILES)
    monkeypatch.setenv("VBPREDICT_MODEL_DIR", str(tmp_path / "model"))
    with TestClient(create_app()) as c:
        assert c.get("/health").json()["teams"] == len(predictor.teams)


def test_export_refuses_incomplete_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError, match="vbpredict.train"):
        export_bundle(tmp_path, tmp_path / "model")


def test_export_removes_stale_files(predictor, tmp_path):  # noqa: F811
    dst = tmp_path / "model"
    dst.mkdir()
    (dst / "old.txt").write_text("stale")
    export_bundle(predictor.source_dir, dst)
    assert not (dst / "old.txt").exists()


def test_app_loads_bundle_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("VBPREDICT_MODEL_DIR", str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="vbpredict.train"):
        with TestClient(create_app()):
            pass


def test_serving_requirements_agree_with_the_full_pins():
    """requirements-serve.txt is a subset of requirements.txt with identical versions."""
    from pathlib import Path

    def pins(name):
        lines = (Path(__file__).parents[1] / name).read_text().splitlines()
        # xgboost-cpu is the same library as xgboost, minus the GPU extras
        return {k.lower().replace("-cpu", ""): v
                for k, v in (l.split("==") for l in lines if l and not l.startswith("#"))}

    full, serve = pins("requirements.txt"), pins("requirements-serve.txt")
    assert serve
    assert {k: full.get(k) for k in serve} == serve


def test_predict_explains_each_model(client, predictor):  # noqa: F811
    a, b = predictor.teams[0], predictor.teams[6]
    body = client.post("/predict", json={"team": a, "opponent": b, "location": "Home"}).json()
    for result in body["models"].values():
        ex = result["explanation"]
        assert ex["baseline"] == 0.5 and len(ex["groups"]) == len(GROUPS) and ex["details"]
        move = (result["win_probability"] - 0.5) * 100
        assert sum(g["push"] for g in ex["groups"]) == pytest.approx(move, abs=1e-6)


def test_front_end_draws_the_explanation():
    from pathlib import Path
    docs = Path(__file__).parents[1] / "docs"
    assert 'id="pushes"' in (docs / "index.html").read_text()
    assert "renderWhy" in (docs / "app.js").read_text()
