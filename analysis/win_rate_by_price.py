"""Analyze calibration reliability by trade volume tier.

For each price level, computes the confidence interval width based on
the number of trades. Markets with more trades at a given price produce
tighter, more reliable calibration. This tells us which EV estimates
to trust and which are noise.

Outputs:
  - calibration_confidence.csv: price, n_trades, win_rate, ci_95_lower, ci_95_upper, ci_width
  - calibration_confidence_by_category.csv: same but per-category
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import duckdb
import pandas as pd


from classify import classify_question


# Folder holding data/polymarket/ from github.com/Jon-Becker/prediction-market-analysis
BASE_DIR = Path(os.environ.get("DATASET_DIR", "."))
TRADES_DIR = BASE_DIR / "data" / "polymarket" / "trades"
MARKETS_DIR = BASE_DIR / "data" / "polymarket" / "markets"
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", Path(__file__).parent.parent / "results"))


def run_confidence_analysis():
    con = duckdb.connect()

    print("Step 1: Loading markets...")
    markets_df = con.execute(
        f"""
        SELECT id, question, clob_token_ids, outcome_prices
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

    con.execute("CREATE TABLE token_resolution (token_id VARCHAR, won BOOLEAN, category VARCHAR)")
    rows = [(tid, won, token_category.get(tid, "Other")) for tid, won in token_won.items()]
    con.executemany("INSERT INTO token_resolution VALUES (?, ?, ?)", rows)

    print(f"  {len(token_won)} resolved tokens")

    # Query trades grouped by category and price
    print("Step 2: Aggregating trades by category and price...")
    df = con.execute(f"""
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
            WHERE t.taker_amount > 0 AND t.maker_amount > 0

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
            WHERE t.taker_amount > 0 AND t.maker_amount > 0
        )
        SELECT category, price, COUNT(*) as n_trades, SUM(CASE WHEN won THEN 1 ELSE 0 END) as wins,
               100.0 * SUM(CASE WHEN won THEN 1 ELSE 0 END) / COUNT(*) as win_rate
        FROM positions WHERE price >= 1 AND price <= 99
        GROUP BY category, price ORDER BY category, price
    """).df()

    print(f"  {df['n_trades'].sum():,} total trades across {df['category'].nunique()} categories")

    # Compute confidence intervals
    z = 1.96  # 95% CI

    records = []
    for _, row in df.iterrows():
        p_hat = row["win_rate"] / 100.0
        n = row["n_trades"]
        if n > 0 and 0 < p_hat < 1:
            se = math.sqrt(p_hat * (1 - p_hat) / n)
            ci_lower = max(0, (p_hat - z * se)) * 100
            ci_upper = min(1, (p_hat + z * se)) * 100
            ci_width = ci_upper - ci_lower
        else:
            ci_lower = row["win_rate"]
            ci_upper = row["win_rate"]
            ci_width = 0.0

        # Sharpe-like ratio: signal / noise
        mispricing = row["win_rate"] - row["price"]
        sharpe = mispricing / (ci_width / 2) if ci_width > 0.01 else 0.0

        records.append({
            "category": row["category"],
            "price": int(row["price"]),
            "n_trades": int(n),
            "win_rate": round(row["win_rate"], 4),
            "ci_95_lower": round(ci_lower, 4),
            "ci_95_upper": round(ci_upper, 4),
            "ci_width_pp": round(ci_width, 4),
            "mispricing_pp": round(mispricing, 4),
            "signal_to_noise": round(sharpe, 3),
        })

    result_df = pd.DataFrame(records)

    # Save per-category
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_DIR / "calibration_confidence_by_category.csv", index=False)

    # Also compute global aggregated view
    global_df = result_df.groupby("price").agg({
        "n_trades": "sum",
        "win_rate": lambda x: (x * result_df.loc[x.index, "n_trades"]).sum() / result_df.loc[x.index, "n_trades"].sum(),
    }).reset_index()

    # Recompute CIs for global
    global_records = []
    for _, row in global_df.iterrows():
        p_hat = row["win_rate"] / 100.0
        n = row["n_trades"]
        if n > 0 and 0 < p_hat < 1:
            se = math.sqrt(p_hat * (1 - p_hat) / n)
            ci_lower = max(0, (p_hat - z * se)) * 100
            ci_upper = min(1, (p_hat + z * se)) * 100
            ci_width = ci_upper - ci_lower
        else:
            ci_lower = ci_upper = row["win_rate"]
            ci_width = 0.0

        global_records.append({
            "price": int(row["price"]),
            "n_trades": int(n),
            "win_rate": round(row["win_rate"], 4),
            "ci_95_lower": round(ci_lower, 4),
            "ci_95_upper": round(ci_upper, 4),
            "ci_width_pp": round(ci_width, 4),
        })

    global_result = pd.DataFrame(global_records)
    global_result.to_csv(OUTPUT_DIR / "calibration_confidence.csv", index=False)

    # Print summary stats
    print("\n=== CONFIDENCE INTERVAL SUMMARY ===")
    print("\nGlobal calibration CI widths by price range:")
    for lo, hi, label in [(1, 10, "1-10¢"), (10, 30, "10-30¢"), (30, 70, "30-70¢"), (70, 90, "70-90¢"), (90, 99, "90-99¢")]:
        subset = global_result[(global_result["price"] >= lo) & (global_result["price"] <= hi)]
        avg_ci = subset["ci_width_pp"].mean()
        avg_n = subset["n_trades"].mean()
        print(f"  {label}: avg CI width = {avg_ci:.3f}pp, avg trades/price = {avg_n:,.0f}")

    print("\nPer-category CI widths (avg across all prices):")
    cat_summary = result_df.groupby("category").agg({
        "n_trades": "sum",
        "ci_width_pp": "mean",
    }).sort_values("n_trades", ascending=False)
    for cat, row in cat_summary.iterrows():
        print(f"  {cat}: avg CI = {row['ci_width_pp']:.3f}pp, total trades = {row['n_trades']:,.0f}")

    # Find most exploitable: high signal-to-noise mispricings
    print("\n=== TOP EXPLOITABLE MISPRICINGS (|signal/noise| > 2) ===")
    exploitable = result_df[abs(result_df["signal_to_noise"]) > 2].sort_values("signal_to_noise", key=abs, ascending=False).head(20)
    print(exploitable[["category", "price", "n_trades", "win_rate", "mispricing_pp", "ci_width_pp", "signal_to_noise"]].to_string(index=False))

    return result_df, global_result


if __name__ == "__main__":
    run_confidence_analysis()
