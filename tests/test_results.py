import csv
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from classify import classify_question


def rows(name):
    with open(ROOT / "results" / f"{name}.csv") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("question, category", [
    ("Will the Lakers beat the Celtics?", "Sports"),
    ("Will Bitcoin reach $100,000?", "Crypto"),
    ("Will the Fed announce a rate cut in March?", "Finance"),
    ("Who will win the presidential election?", "Politics"),
    ("Something unrelated", "Other"),
    ("", "Other"),
])
def test_classifier(question, category):
    assert classify_question(question) == category


def test_summary_matches_the_category_rows():
    cats, total = rows("calibration_backtest"), rows("calibration_backtest_summary")[0]
    n = sum(int(c["n_test_trades"]) for c in cats)
    assert n == int(total["total_test_trades"])
    for kind in ("global", "category"):
        mean = sum(float(c[f"{kind}_brier"]) * int(c["n_test_trades"]) for c in cats) / n
        assert mean == pytest.approx(float(total[f"weighted_{kind}_brier"]), abs=2e-6)


def test_every_price_is_covered_from_both_sides():
    prices = {int(r["price"]): float(r["win_rate"]) for r in rows("calibration_confidence")}
    assert sorted(prices) == list(range(1, 100))
    for p in range(1, 50):
        assert prices[p] + prices[100 - p] == pytest.approx(100, abs=1.5)
