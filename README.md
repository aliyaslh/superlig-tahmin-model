# Süper Lig season forecaster

![tests](https://github.com/aliyaslh/superlig-tahmin-model/actions/workflows/tests.yml/badge.svg)

Probabilistic end-of-season forecasts for the Turkish Süper Lig: title, top-4, and relegation odds for every team, plus win/draw/loss probabilities for every remaining fixture.

The project's emphasis is on **honest evaluation**. Every model component had to beat a simpler baseline in a nested out-of-sample test before it went into production. Several did not, and those are switched off (see [What didn't work](#what-didnt-work)).

![Expected final table](docs/standings.jpg)

## How it works

1. **Team strength.** A time-weighted [Dixon-Coles](https://doi.org/10.1111/1467-9876.00065) Poisson model with ridge regularisation, fitted to results since 2019-20. It estimates attack, defence and home advantage. The time-decay half-life (120 days) and ridge strength were chosen by nested cross-validation.
2. **Parameter uncertainty.** The Laplace approximation gives a covariance for the fitted parameters. The simulation draws 200 parameter sets from it, so the forecast reflects uncertainty about team strength as well as match randomness. Without this, top teams would look overconfident.
3. **Monte Carlo season.** All remaining fixtures are simulated 20,000 times. Final tables apply the official Süper Lig tiebreakers: head-to-head points among tied teams, then head-to-head goal difference, then overall goal difference, then goals scored.
4. **Match importance.** For each fixture, the model measures how much a win versus a loss changes a team's title, top-4 or relegation probability. This is computed within each parameter draw, so it is not confounded by team strength.
5. **Static dashboard.** `export_dash.py` and `build_site.py` turn the results into a dependency-free static site.

## Evaluation

The data is 1,151 out-of-sample matches from 2023-24 to 2026-27. Each season is predicted using only information available before each match. Hyperparameters for a season are chosen using earlier seasons only. Confidence intervals come from a week-block bootstrap.

| Model | RPS ↓ | Log-loss ↓ | Accuracy |
|---|---|---|---|
| Naive (league base rates) | 0.2273 | 1.066 | 45.7% |
| **Dixon-Coles (production)** | **0.1972** | **0.981** | **52.6%** |
| + form & head-to-head branches | 0.1970 | 0.981 | 52.1% |
| Pi-ratings (ordered logit) | 0.1983 | 0.983 | 52.6% |
| Dixon-Coles + pi-ratings ensemble | 0.1964 | 0.977 | 52.7% |

Against the naive baseline the strength model improves RPS by 0.030, 95% CI [−0.038, −0.022]. None of the other additions is significantly better than the production model, so they stay out of the forecast.

**Season-level backtest.** For each season from 2020-21 to 2025-26, results after 12 December were hidden and the remaining season was forecast:
- The model's favourite won the title in 3 of 6 seasons. The sum of favourite probabilities was 3.6, which is consistent with that.
- The eventual champion was never given less than 16%.
- 11 of the 18 relegated teams were among the model's three highest relegation risks.

## What didn't work

- **Form and head-to-head adjustments.** Branches built on recent form (an AHP-TOPSIS performance profile) and on head-to-head history made no significant out-of-sample difference and slightly hurt calibration. Both are off.
- **Coach changes.** I compiled 223 managerial changes since 2019 and tested down-weighting matches played under the previous coach by factors from 1.0 to 0.2. Every down-weighting made forecasts *worse* (RPS 0.1970 → 0.2012). Recency weighting already captures most of the effect.
- **Temperature scaling.** No significant calibration gain, so it is not applied.

## Engineering

- **85 tests.** They cover score-matrix correctness, gradient checks, look-ahead leakage, tiebreak rules, simulation invariants, data integrity and the evaluation pipeline.
- **Mutation testing.** `tools/mutation.py` injects 52 deliberate bugs into the model code and checks that the test suite catches each one. It currently catches 52 of 52.
- **Automation.** A private deployment runs the full pipeline daily on GitHub Actions: download results, run tests, simulate, rebuild the site. This repository runs the tests on every push and weekly against fresh data.

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python update_data.py --all   # download match results (not redistributed here)
.venv/bin/python -m pytest -q
.venv/bin/python run.py                 # simulation -> output/predictions.json
.venv/bin/python export_dash.py && .venv/bin/python build_site.py
.venv/bin/python -m http.server -d site # open http://localhost:8000
```

`evaluate.py` reproduces the out-of-sample evaluation and `backtest.py` the calibration of secondary settings.

Code comments and the dashboard are in Turkish.

## Notes

- Match results come from a public fixtures feed and are downloaded at run time; they are not included in this repository. `data/events.json` lists this season's managerial changes with sources, for display only.
- The forecasts are statistical estimates for information, **not betting advice**.
- Built with the help of Claude (Anthropic) as a coding assistant.
