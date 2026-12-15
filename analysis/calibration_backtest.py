"""Backtest: Category-specific calibration vs Global calibration.

Compares Brier score, ECE, and log loss between:
  1. Global calibration (one win_rate table for all categories)
  2. Category-specific calibration (per-category tables)

Uses the full 404M+ Polymarket trade dataset. Splits data into train/test
by time (first 80% of blocks = train, last 20% = test) to avoid leakage.

Outputs:
  - calibration_backtest.csv: per-category Brier/ECE comparison
  - calibration_backtest_summary.csv: aggregate improvement stats
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import duckdb
import pandas as pd


from classify import classify_question


# Folder holding data/polymarket/ from github.com/Jon-Becker/prediction-market-analysis
BASE_DIR = Path(os.environ.get("DATASET_DIR", "."))
TRADES_DIR = BASE_DIR / "data" / "polymarket" / "trades"
MARKETS_DIR = BASE_DIR / "data" / "polymarket" / "markets"
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", Path(__file__).parent.parent / "results"))


def run_backtest():
    con = duckdb.connect()

    print("Step 1: Loading markets and building resolution mapping...")
    markets_df = con.execute(
        f"""
        SELECT id, question, clob_token_ids, outcome_prices, market_maker_address
        FROM '{MARKETS_DIR}/*.parquet'
        WHERE closed = true
        """
    ).df()

    token_won: dict[str, bool] = {}
    token_category: dict[str, str] = {}

    for _, row in markets_df.iterrows():
        try:
            prices = json.loads(row["outcome_prices"]) if row["outcome_prices"] else None
            if not prices or len(prices) != 2:
                continue
            p0, p1 = float(prices[0]), float(prices[1])
            winning_outcome = None
            if p0 > 0.99 and p1 < 0.01:
                winning_outcome = 0
            elif p0 < 0.01 and p1 > 0.99:
                winning_outcome = 1
            else:
                continue

            category = classify_question(row.get("question", ""))
            token_ids = json.loads(row["clob_token_ids"]) if row["clob_token_ids"] else None
            if token_ids and len(token_ids) == 2:
                token_won[token_ids[0]] = winning_outcome == 0
                token_won[token_ids[1]] = winning_outcome == 1
                token_category[token_ids[0]] = category
                token_category[token_ids[1]] = category
        except (json.JSONDecodeError, ValueError, TypeError):
            continue

    print(f"  Resolved {len(token_won)} tokens across {len(set(token_category.values()))} categories")

    # Register token tables
    con.execute("CREATE TABLE token_resolution (token_id VARCHAR, won BOOLEAN, category VARCHAR)")
    rows = [(tid, won, token_category.get(tid, "Other")) for tid, won in token_won.items()]
    con.executemany("INSERT INTO token_resolution VALUES (?, ?, ?)", rows)

    # Find block split point (80/20 by block number)
    print("Step 2: Finding train/test split point...")
    split = con.execute(f"""
        SELECT PERCENTILE_DISC(0.8) WITHIN GROUP (ORDER BY block_number) as split_block
        FROM '{TRADES_DIR}/*.parquet'
        WHERE block_number > 0
    """).fetchone()[0]
    print(f"  Split block: {split}")

    # Build TRAIN calibration tables (global + per-category)
    print("Step 3: Building TRAIN calibration tables (this takes ~2 minutes)...")

    # Global train calibration
    global_train = con.execute(f"""
        WITH positions AS (
            SELECT
                CASE
                    WHEN t.maker_asset_id = '0' THEN ROUND(100.0 * t.maker_amount / t.taker_amount)
                    ELSE ROUND(100.0 * t.taker_amount / t.maker_amount)
                END AS price,
                tr.won
            FROM '{TRADES_DIR}/*.parquet' t
            INNER JOIN token_resolution tr ON (
                CASE WHEN t.maker_asset_id = '0' THEN t.taker_asset_id ELSE t.maker_asset_id END = tr.token_id
            )
            WHERE t.taker_amount > 0 AND t.maker_amount > 0 AND t.block_number <= {split}

            UNION ALL

            SELECT
                CASE
                    WHEN t.maker_asset_id = '0' THEN ROUND(100.0 - 100.0 * t.maker_amount / t.taker_amount)
                    ELSE ROUND(100.0 - 100.0 * t.taker_amount / t.maker_amount)
                END AS price,
                NOT tr.won AS won
            FROM '{TRADES_DIR}/*.parquet' t
            INNER JOIN token_resolution tr ON (
                CASE WHEN t.maker_asset_id = '0' THEN t.taker_asset_id ELSE t.maker_asset_id END = tr.token_id
            )
            WHERE t.taker_amount > 0 AND t.maker_amount > 0 AND t.block_number <= {split}
        )
        SELECT price, COUNT(*) as n, 100.0 * SUM(CASE WHEN won THEN 1 ELSE 0 END) / COUNT(*) as win_rate
        FROM positions WHERE price >= 1 AND price <= 99
        GROUP BY price ORDER BY price
    """).df()

    global_cal = dict(zip(global_train["price"].astype(int), global_train["win_rate"]))
    print(f"  Global train: {global_train['n'].sum():,} trades")

    # Category train calibration
    cat_train = con.execute(f"""
        WITH positions AS (
            SELECT
                CASE
                    WHEN t.maker_asset_id = '0' THEN ROUND(100.0 * t.maker_amount / t.taker_amount)
                    ELSE ROUND(100.0 * t.taker_amount / t.maker_amount)
                END AS price,
                tr.won,
                tr.category
            FROM '{TRADES_DIR}/*.parquet' t
            INNER JOIN token_resolution tr ON (
                CASE WHEN t.maker_asset_id = '0' THEN t.taker_asset_id ELSE t.maker_asset_id END = tr.token_id
            )
            WHERE t.taker_amount > 0 AND t.maker_amount > 0 AND t.block_number <= {split}

            UNION ALL

            SELECT
                CASE
                    WHEN t.maker_asset_id = '0' THEN ROUND(100.0 - 100.0 * t.maker_amount / t.taker_amount)
                    ELSE ROUND(100.0 - 100.0 * t.taker_amount / t.maker_amount)
                END AS price,
                NOT tr.won AS won,
                tr.category
            FROM '{TRADES_DIR}/*.parquet' t
            INNER JOIN token_resolution tr ON (
                CASE WHEN t.maker_asset_id = '0' THEN t.taker_asset_id ELSE t.maker_asset_id END = tr.token_id
            )
            WHERE t.taker_amount > 0 AND t.maker_amount > 0 AND t.block_number <= {split}
        )
        SELECT category, price, COUNT(*) as n, 100.0 * SUM(CASE WHEN won THEN 1 ELSE 0 END) / COUNT(*) as win_rate
        FROM positions WHERE price >= 1 AND price <= 99
        GROUP BY category, price ORDER BY category, price
    """).df()

    cat_cal: dict[str, dict[int, float]] = {}
    for _, row in cat_train.iterrows():
        cat = row["category"]
        if cat not in cat_cal:
            cat_cal[cat] = {}
        cat_cal[cat][int(row["price"])] = row["win_rate"]

    print(f"  Category train: {len(cat_cal)} categories built")
    for c, d in sorted(cat_cal.items()):
        print(f"    {c}: {len(d)} price levels")

    # Evaluate on TEST set
    print("Step 4: Evaluating on TEST set (last 20% of trades)...")
    test_data = con.execute(f"""
        WITH positions AS (
            SELECT
                CASE
                    WHEN t.maker_asset_id = '0' THEN ROUND(100.0 * t.maker_amount / t.taker_amount)
                    ELSE ROUND(100.0 * t.taker_amount / t.maker_amount)
                END AS price,
                tr.won,
                tr.category
            FROM '{TRADES_DIR}/*.parquet' t
            INNER JOIN token_resolution tr ON (
                CASE WHEN t.maker_asset_id = '0' THEN t.taker_asset_id ELSE t.maker_asset_id END = tr.token_id
            )
            WHERE t.taker_amount > 0 AND t.maker_amount > 0 AND t.block_number > {split}

            UNION ALL

            SELECT
                CASE
                    WHEN t.maker_asset_id = '0' THEN ROUND(100.0 - 100.0 * t.maker_amount / t.taker_amount)
                    ELSE ROUND(100.0 - 100.0 * t.taker_amount / t.maker_amount)
                END AS price,
                NOT tr.won AS won,
                tr.category
            FROM '{TRADES_DIR}/*.parquet' t
            INNER JOIN token_resolution tr ON (
                CASE WHEN t.maker_asset_id = '0' THEN t.taker_asset_id ELSE t.maker_asset_id END = tr.token_id
            )
            WHERE t.taker_amount > 0 AND t.maker_amount > 0 AND t.block_number > {split}
        )
        SELECT category, price, COUNT(*) as n, SUM(CASE WHEN won THEN 1 ELSE 0 END) as wins
        FROM positions WHERE price >= 1 AND price <= 99
        GROUP BY category, price ORDER BY category, price
    """).df()

    print(f"  Test set: {test_data['n'].sum():,} trades")

    # Compute Brier scores
    results = []
    eps = 1e-6

    for cat in test_data["category"].unique():
        cat_data = test_data[test_data["category"] == cat]
        cat_n = cat_data["n"].sum()

        global_brier_sum = 0.0
        cat_brier_sum = 0.0
        global_ece_sum = 0.0
        cat_ece_sum = 0.0
        global_logloss_sum = 0.0
        cat_logloss_sum = 0.0

        for _, row in cat_data.iterrows():
            price = int(row["price"])
            n = row["n"]
            wins = row["wins"]
            losses = n - wins
            actual_wr = wins / n if n > 0 else 0.5

            # Global prediction
            global_pred = global_cal.get(price, float(price)) / 100.0
            global_pred = max(eps, min(1 - eps, global_pred))

            # Category prediction (fallback to global if no data)
            if cat in cat_cal and price in cat_cal[cat]:
                cat_pred = cat_cal[cat][price] / 100.0
            else:
                cat_pred = global_pred
            cat_pred = max(eps, min(1 - eps, cat_pred))

            # Brier: wins*(pred-1)^2 + losses*(pred-0)^2
            global_brier_sum += wins * (global_pred - 1)**2 + losses * global_pred**2
            cat_brier_sum += wins * (cat_pred - 1)**2 + losses * cat_pred**2

            # ECE: |actual - predicted| weighted by n
            global_ece_sum += n * abs(actual_wr - global_pred)
            cat_ece_sum += n * abs(actual_wr - cat_pred)

            # Log loss
            global_logloss_sum += wins * (-math.log(global_pred)) + losses * (-math.log(1 - global_pred))
            cat_logloss_sum += wins * (-math.log(cat_pred)) + losses * (-math.log(1 - cat_pred))

        results.append({
            "category": cat,
            "n_test_trades": int(cat_n),
            "global_brier": round(global_brier_sum / cat_n, 6) if cat_n > 0 else None,
            "category_brier": round(cat_brier_sum / cat_n, 6) if cat_n > 0 else None,
            "brier_improvement_pct": round(100 * (1 - cat_brier_sum / global_brier_sum), 3) if global_brier_sum > 0 else 0,
            "global_ece": round(global_ece_sum / cat_n, 6) if cat_n > 0 else None,
            "category_ece": round(cat_ece_sum / cat_n, 6) if cat_n > 0 else None,
            "ece_improvement_pct": round(100 * (1 - cat_ece_sum / global_ece_sum), 3) if global_ece_sum > 0 else 0,
            "global_logloss": round(global_logloss_sum / cat_n, 6) if cat_n > 0 else None,
            "category_logloss": round(cat_logloss_sum / cat_n, 6) if cat_n > 0 else None,
            "logloss_improvement_pct": round(100 * (1 - cat_logloss_sum / global_logloss_sum), 3) if global_logloss_sum > 0 else 0,
        })

    df = pd.DataFrame(results).sort_values("n_test_trades", ascending=False)

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "calibration_backtest.csv", index=False)

    # Summary
    total_n = df["n_test_trades"].sum()
    weighted_global_brier = sum(r["global_brier"] * r["n_test_trades"] for r in results if r["global_brier"]) / total_n
    weighted_cat_brier = sum(r["category_brier"] * r["n_test_trades"] for r in results if r["category_brier"]) / total_n

    summary = {
        "total_test_trades": int(total_n),
        "weighted_global_brier": round(weighted_global_brier, 6),
        "weighted_category_brier": round(weighted_cat_brier, 6),
        "overall_brier_improvement_pct": round(100 * (1 - weighted_cat_brier / weighted_global_brier), 3),
    }

    print("\n=== RESULTS ===")
    print(df[["category", "n_test_trades", "global_brier", "category_brier", "brier_improvement_pct", "global_ece", "category_ece", "ece_improvement_pct"]].to_string(index=False))
    print(f"\n=== SUMMARY ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    pd.DataFrame([summary]).to_csv(OUTPUT_DIR / "calibration_backtest_summary.csv", index=False)

    return df, summary


if __name__ == "__main__":
    run_backtest()
