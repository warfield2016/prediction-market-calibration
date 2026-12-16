# Prediction Market Calibration

[![CI](https://github.com/warfield2016/prediction-market-calibration/actions/workflows/ci.yml/badge.svg)](https://github.com/warfield2016/prediction-market-calibration/actions/workflows/ci.yml)

Checks how often Polymarket prices come true, and scores the result with the Brier score.

**Live site: https://warfield2016.github.io/prediction-market-calibration/**

## What I found

- Outcomes priced from 3 to 25 cents won less often than their price implied, by 0.2 to 1.7 percentage points.
- A separate calibration table per category barely helps: the Brier score improved by 0.15% across 143 million test positions, and got worse for Politics, Entertainment, Esports and Finance.

The analysis was run in March 2026.

## How it works

```
analysis/classify.py               sort questions into categories by keyword
analysis/win_rate_by_price.py      actual win rate at each price from 1 to 99 cents
analysis/calibration_backtest.py   learn from the earliest 80% of trades, score the latest 20%
results/                           output files, read directly by the site
index.html                         the site: plain HTML and JavaScript, no build step
```

## Run it

Download the dataset from [Jon Becker's prediction-market-analysis](https://github.com/Jon-Becker/prediction-market-analysis) (36 GB compressed), then:

```bash
pip install duckdb pandas
DATASET_DIR=/path/to/prediction-market-analysis python analysis/win_rate_by_price.py
DATASET_DIR=/path/to/prediction-market-analysis python analysis/calibration_backtest.py
```

Tests check the classifier and that the published results add up:

```bash
pip install pytest && pytest
```

## Limits

- Every trade is counted from both sides, so there are half as many trades as positions.
- Trades in the same market share one outcome and are not independent, so the confidence intervals in `results/` are too narrow.
- Keyword categories put some markets in the wrong group.

## Credit

The trade data and the project this analysis started in are by [Jon Becker](https://github.com/Jon-Becker/prediction-market-analysis) (MIT license).
