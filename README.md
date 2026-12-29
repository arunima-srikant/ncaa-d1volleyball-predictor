# NCAA D1 Volleyball Match Predictor

Pick two NCAA Division I women's volleyball teams and get each side's chance of winning. It is a complete, deployed system: a data pipeline, feature engineering, walk-forward evaluation, two models, a containerized prediction API, a web front end and automated retraining.

**Live site:** https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/
**Model monitor:** https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/monitor.html
**Simulator:** https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/simulator.html
**Tournament replay:** https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/tournament.html

**Team styles:** https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/styles.html
**API docs:** https://ncaa-d1volleyball-predictor.onrender.com/docs

The API runs on a free Render plan that sleeps when idle, so the first request after a quiet spell can take up to a minute. The page tells you when that is happening.

It extends my DTSC484 graduation project, a research study of the same problem. Re-implementing it as a system turned up and fixed several problems in the original setup, described under [What changed from the thesis](#what-changed-from-the-thesis).

## How well it works

Each season from 2022-23 to 2025-26 was predicted using only earlier seasons (walk-forward evaluation), so every score below is on matches the model had never seen. 19,361 matches in total.

| Model | Winner picked correctly | ROC-AUC | Log loss | Brier |
|---|---|---|---|---|
| Logistic regression | 76.8% | 0.851 | 0.471 | 0.156 |
| XGBoost | 76.8% | 0.848 | 0.476 | 0.157 |

Each match counts once, using the average of the two teams' points of view. The [model monitor](https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/monitor.html) also shows calibration (a team given 80% wins about 80% of the time), accuracy by how far into the season a match falls, and a replay of every 2025-26 match.

The numbers have limits worth knowing. Accuracy is lower early in a season (about 75% over a team's first three matches, about 77% to 78% later), because ratings carry over from last year before much has been played. Roster turnover helps with that, but the models still do not know who the incoming transfers and freshmen are, or about injuries and lineup changes during the season.

## Season and bracket simulator

The [simulator page](https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/simulator.html) strings single-match odds into a whole conference season (every team hosts every other team once) or a seeded single-elimination bracket, and plays it 50,000 times per model.

- **One batch of predictions, then fast simulation.** Every pairing in the field is scored in one vectorized call (`Predictor.pair_matrices`, tested to equal the one-at-a-time `predict`), then NumPy plays the format. A 64-team bracket takes about a quarter of a second.
- **Honest ranges.** A model that is right 77% of the time per match can still be well off about a season, since an error about one team repeats in all its matches. Each simulated "world" first nudges every team's strength by a random amount, then plays the format; the 90% range is the spread of the answer across worlds, with the counting noise of each world removed. The size of the nudge is measured, not guessed: how far each team's results strayed from the model's expectations in its first ten matches of each held-out season (about 0.35 to 0.46 in log-odds), saved by training in `simulation.json`.
- **Same request, same numbers.** The random seed comes from the request, and results are cached.
- **Stated assumptions.** Matches are independent, ratings stay fixed, ties are broken at random, and the real schedule of an unplayed season is not in the data, so the season is a hypothetical full round robin.

API: `POST /simulate` with `{"format": "round_robin" | "bracket", "teams": [...]}` (bracket teams in seed order) and `GET /team-info` for teams, conferences and ratings.

## NCAA tournament replay

The [tournament page](https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/tournament.html) replays the 2022 to 2025 NCAA tournaments the way the models would have seen them on the eve of the first match, and sets that beside what happened.

- **No peeking.** Each tournament uses models trained only on earlier seasons (the walk-forward split for that season) and a team snapshot built from matches before the first tournament match (`build_state` with a cut-off date).
- **The real bracket.** The postseason is tagged inside the opponent's name in the upstream data, which the regular cleaning step does not resolve, so `tournament.py` has its own parser. The 64-team bracket is rebuilt backwards from the final (each team's previous match is a branch) and checked for completeness. Pod hosts are found from who played at home; hosts play rounds one and two at home in the simulation, everything else is on a neutral court.
- **Two kinds of evidence.** Per-match scores on every tournament match (249 scored matches: 81.5% right for the two models averaged, 82.7% for logistic regression, against 79.9% for always picking the higher-rated team), and simulated odds of each team reaching each round, compared with how far it really got, with a calibration table pooled over all tournaments. One tournament is an anecdote: the champions were given 23%, 11%, 6% and about 1%.
- **A late-season spread.** The simulator page uses a wide strength spread because ratings are unsure early in a season; the replay uses the spread measured after a team's 20th match (about 0.04 to 0.19 in log-odds), when ratings have caught up.
- **Gaps are labeled.** The upstream 2025-26 file has no rows for three tournament teams, so their ratings are estimated (middle of the field's 16 lowest-rated teams), the page marks them, and matches they played are left out of the scores.

Run `python -m vbpredict.tournament` after training; `export` copies its output to `docs/data/tournaments.json`.

## Team styles

The [styles page](https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/styles.html) describes how each team plays and asks whether style matters beyond team strength.

- **Two plain scales, not clusters.** K-means on the per-set box-score statistics gave silhouette scores of only about 0.13 to 0.2: teams do not bunch into natural groups, and the biggest split was just strong versus weak. So each team is placed on *rally length* (attacks and digs per set) and *serve aggression* (aces and missed serves per set), each compared with the same season's teams, giving four named styles. Teams within 0.25 standard deviations of a dividing line are marked borderline.
- **Leakage trap, shown on purpose.** Labelling teams by the season they are judged in makes some matchups look 3 to 6 points off what ratings predict, because winning changes the statistics that define the label. Using each team's style from the *previous* season, every gap shrinks to about one point or less (within chance). The page shows both versions.
- **Where it appears.** A style line under the predictor scoreboard, "fill by playing style" on the simulator, and the Team styles page.

Run `python -m vbpredict.styles` after training; `export` copies `styles.json` into the model bundle and `docs/data/`.

## Match tracker

The [tracker page](https://arunima-srikant.github.io/ncaa-d1volleyball-predictor/tracker.html) shows how the chance of winning changes with every point. It can replay 246 real NCAA tournament matches, or follow a match whose score you type in.

- **Rules learned from real rallies.** About 3.9 million rallies from the play-by-play files (`pbp.py` turns each file into one row per rally; the score changes between serves show who won). The one league-wide rule is that serving costs a team a little: the serving side wins 43.1% of rallies.
- **One strength setting per match.** Before the first serve the setting is chosen so the match, played out from 0-0, gives exactly the pre-match prediction; as points are played it is updated from the rallies seen so far (`rally.py`, a grid of 61 possible settings and exact set and match dynamic programs, with win-by-2, 25-point sets, a 15-point fifth set and serve order).
- **Tested on matches it never saw.** 10,098 matches with walk-forward pre-match odds; the serving rule for the test was learned from 2021 alone. Average error 0.387 against 0.508 for the pre-match odds, and the stated chances matched reality (for example, moments in deciding sets that it called 79% went on to win 81%).
- **Two things measured and reported.** (1) The apparent "momentum" in serving streaks is fully explained by team strength: a fixed-strength model predicts the real win rates by streak length to within half a point. (2) A "trailing teams rally harder" effect looked real in a first fit but was an artifact of estimating on the same data; tested out of sample it made predictions worse, so it was removed.
- **Browser and server agree.** `docs/rally.js` mirrors `rally.py`; `tests/test_rally_js.py` runs both and checks they match to nine decimal places.

- **A court you can watch.** For every replayed match, `plays.py` keeps the touch-by-touch record of each rally (serve, receive, set, attack, dig, block, and how the point ended) and `docs/court.js` animates it on a top-down court. The data says who touched the ball and what they did, not where they stood, so touches are drawn at typical spots, and the page says so. Detail loads one season at a time (about 0.6 MB each).

Commands: `python -m vbpredict.rally_eval` (one time; streams about 3 GB, caches each season, writes `docs/data/rally.json`) and `python -m vbpredict.replays` (after `python -m vbpredict.tournament`; writes `docs/data/replays.json` from the small committed extract `data/pbp_tournament.csv.gz`) followed by `python -m vbpredict.plays` (writes `docs/data/plays_<season>.json` from `data/pbp_tournament_events.csv.gz`).

## Screenshots

![Watching a real national final on the court view](assets/demo.gif)

| | |
|---|---|
| ![Predictor](assets/screens/predictor.png) **Predictor.** Pick two teams and see each side's chance of winning, and why. | ![Match tracker](assets/screens/tracker-replay.png) **Match tracker.** Replay real tournament matches point by point, or track your own. |
| ![Tournament replay](assets/screens/tournament.png) **Tournament replay.** How the model would have called each of the last four NCAA tournaments. | ![Team styles](assets/screens/styles.png) **Team styles.** Four ways of playing, and how they match up. |
| ![Model monitor](assets/screens/monitor.png) **Model monitor.** How the predictions have held up on matches played. | |

Retake the screenshots any time with `python scripts/make_screenshots.py` (instructions in the file).

## Architecture

```mermaid
flowchart LR
    A[ncaavolleyballr<br/>match and player CSVs] -->|vbpredict.data<br/>pinned to a commit| B[data/raw]
    A2[Sports-Roster-Data<br/>preseason rosters] -->|vbpredict.player_data<br/>pinned to a commit| B
    B -->|prepare + features| C[78 pre-match features]
    C -->|walk-forward<br/>evaluation| D[metrics and<br/>track record]
    C -->|train final<br/>models| E[model bundle]
    E -->|vbpredict.export| F[model/<br/>committed, ~5 MB]
    D -->|vbpredict.export| G[docs/data/<br/>committed]
    F --> H[FastAPI in Docker<br/>on Render]
    G --> I[GitHub Pages site]
    H -->|/predict| I
    J[GitHub Actions] -.->|tests, image build,<br/>weekly retrain PR| A
```

- **Data.** Match results come from the open [ncaavolleyballr](https://github.com/JeffreyRStevens/ncaavolleyballr) project. The pipeline tracks the latest data and records the exact commit and a checksum of every file, so each trained model can be traced to the data behind it.
- **Features.** 78 inputs known before a match: Elo rating, recent form, season statistics, head-to-head record, schedule, and roster turnover (the share of last season's points and sets played that comes from players on this year's preseason roster), each also expressed as a difference between the two teams. Players are matched between the stats and roster files by name, and teams through their players. As a check, 78% of last year's freshmen are on this year's roster against 16% of last year's seniors.
- **Training.** Logistic regression and XGBoost. The last training season of each fold is held out for early stopping and for choosing the decision threshold.
- **Serving.** Training saves each team's state at the start of the next season (the same code that builds training features, run on one extra placeholder match per team), so predictions use exactly the training logic. The API averages the model's answer from each team's side, so swapping the teams always gives the mirror result.
- **Explanations.** Each prediction comes with a breakdown of what pushed it toward which team: coefficient times standardized value for logistic regression and SHAP values for XGBoost, rolled up into eight plain-language groups (team rating, home court, recent form and so on). The pushes add up exactly to the move from an even 50% to the final probability.
- **Front end.** Plain HTML, CSS and JavaScript on GitHub Pages. No build step and no framework.
- **Automation.** GitHub Actions runs the tests and builds the container on every push, and checks weekly for a new season of data.

## What changed from the thesis

I ported the thesis features faithfully first, then fixed problems one at a time and measured each fix on the held-out seasons (pooled ROC-AUC across all four test seasons, counting each match from both teams' sides, so these differ slightly from the table above):

| Step | Logistic regression | XGBoost |
|---|---|---|
| Thesis behavior, unchanged | 0.765 | 0.845 |
| Drop 15 running-total count features | 0.853 | 0.850 |
| Fill missing values with training-only medians | 0.853 | 0.850 |
| Update Elo once per match (K = 32) | 0.852 | 0.849 |
| Tune Elo K on the first two seasons only (K = 64) | 0.853 | 0.850 |
| Add roster turnover from player and roster data | 0.854 | 0.852 |

- **Running totals never reset between seasons.** Features such as career kills grew from a median of 377 to 6,707 over the data, so early folds saw values far outside what they were trained on. Logistic regression suffered most, and dropping them was the big win.
- **Elo was applied twice per match** in the original code, which doubled the effective step size. A single update with K = 64 reproduces the thesis ratings exactly (checked to 1e-12). K was then chosen using only the seasons before the first test season, so the choice does not leak into the scores.
- **Medians for missing values** are now computed from training data only and saved for the API.

Roster turnover is a small, real gain: it improves log loss by about 0.002 in both models (95% interval excludes zero in a match bootstrap), helps in three of the four test seasons and hurts in none, and is largest in a team's first six matches. It is worth showing on the page more than it is worth in accuracy.

Head-to-head history is shown on the page but carries little weight in the models. Only about 16% of team pairs have met since 2020, and for those the median is one match.

## Run it yourself

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

Requires Python 3.10 or newer (CI uses 3.14).

```bash
python -m vbpredict.data         # download the match data (pinned to a commit, with checksums)
python -m vbpredict.player_data  # download player stats and rosters (also pinned)
python -m vbpredict.train        # evaluate, train, write artifacts/ (about 2 minutes)
python -m vbpredict.export       # copy the serving bundle to model/ and the site data to docs/data/

uvicorn vbpredict.api:create_app --factory --reload   # API at http://127.0.0.1:8000/docs
```

```bash
docker build -t vbpredict .
docker run --rm -p 8000:8000 vbpredict
```

To try the front end against a local API, serve `docs/` with any static server and open it with `?api=http://127.0.0.1:8000` (the override only works on localhost).

An example request:

```bash
curl -X POST https://ncaa-d1volleyball-predictor.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"team": "Nebraska", "opponent": "Wisconsin", "location": "Home"}'
```

## Project layout

```
config.yaml            every tunable setting (data source, paths, model and feature options)
src/vbpredict/
  config.py            loads and validates config.yaml
  data.py              download season files, pinned to a commit, with a manifest
  prepare.py           clean and standardize matches
  features.py          one function per feature group; switches for each fix
  train.py             walk-forward evaluation, final models, artifacts
  experiments.py       the step-by-step impact table and the Elo K sweep
  explain.py           per-prediction breakdown (logistic coefficients, XGBoost SHAP)
  simulate.py          Monte Carlo seasons and brackets, with strength-uncertainty ranges
  tournament.py        rebuild past NCAA brackets and replay them without peeking
  styles.py            playing styles per team and the style-vs-style check
  pbp.py               play-by-play files turned into one row per rally
  rally.py             rally-by-rally win probability engine
  rally_eval.py        learns the rally rules and tests the in-match probabilities
  replays.py           point-by-point replays of NCAA tournament matches
  plays.py             touch-by-touch detail of those matches for the court view
  players.py           match players and teams, measure returning production
  player_data.py       download player stats and rosters
  serving.py           next-season team state and head-to-head table
  predictor.py         loads the bundle and answers predictions
  api.py               FastAPI app (/predict, /simulate, /teams, /team-info, /model-info, /health)
  monitoring.py        calibration, accuracy by date, season replay
  export.py            copy the serving bundle and site data
  check_data.py        detect a new season file upstream
model/                 the committed bundle the API serves
docs/                  the GitHub Pages site (predictor, simulator and model monitor)
tests/                 automated tests; none touch the real network by default
.github/workflows/     CI and the weekly retrain check
Dockerfile, render.yaml
```

## Automation

- **CI** (`ci.yml`) runs the tests and builds the container on every push and pull request. The container job starts the image and calls `/health` and `/predict`, which catches deployment problems before Render does.
- **Retrain** (`retrain.yml`) runs every Monday. If the source repo has a season file the committed model was not trained on, it downloads the data, retrains, runs the tests and opens a pull request with the refreshed `model/` and `docs/data/`. Nothing is deployed until the pull request is merged. It can also be started by hand, with an option to force a retrain.

## Data and credit

Match and player data: [ncaavolleyballr](https://github.com/JeffreyRStevens/ncaavolleyballr) by Jeffrey R. Stevens (MIT license). Rosters: [Sports-Roster-Data/womens-volleyball](https://github.com/Sports-Roster-Data/womens-volleyball) (University of Maryland, Sports Data Analysis and Visualization). Code: MIT, see `LICENSE`.
