# NCAA D1 Volleyball Match Predictor

An end-to-end system that predicts NCAA Division I women's volleyball match
outcomes from pre-match information only: data pipeline, feature engineering,
walk-forward model evaluation, a prediction API and a web front end.

**Status: work in progress.** This extends my DTSC484 graduation project
(a research study of the same problem) into a deployed, tested system.

## Data

Match data comes from the
[ncaavolleyballr](https://github.com/JeffreyRStevens/ncaavolleyballr) project by
Jeffrey R. Stevens (MIT license). The CSV files are downloaded by the pipeline,
not stored in this repository.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

Requires Python 3.10 or newer.

## Project layout

```
config.yaml          all tunable settings (data source, paths)
src/vbpredict/       the Python package
  config.py          loads and validates config.yaml
tests/               automated tests
```

More modules (data download, features, training, API, front end) will be added
step by step.
