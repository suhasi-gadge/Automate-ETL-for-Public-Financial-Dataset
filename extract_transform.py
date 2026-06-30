#!/usr/bin/env python3
"""
====================
Automated ETL (Extract -> Transform -> Load) pipeline for a public financial
dataset (daily Apple Inc. OHLCV stock prices).

Pipeline overview
-----------------
1. EXTRACT   : download a public CSV of daily OHLCV prices over HTTP.
2. TRANSFORM : apply 5 clearly-documented cleaning / feature rules.
3. LOAD      : write two structured CSV outputs (daily detail + monthly summary).

"""

import argparse
import io
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ----------------------------------------------------------------------------
# Configuration / defaults
# ----------------------------------------------------------------------------
# Public, stable dataset: ~2 years of daily AAPL OHLCV prices (Feb 2015-Feb 2017),
# hosted by Plotly's open datasets repository. Reachable without an API key.
DEFAULT_SOURCE_URL = (
    "https://raw.githubusercontent.com/plotly/datasets/master/"
    "finance-charts-apple.csv"
)
DEFAULT_TICKER = "AAPL"          # column prefix used in the source file (AAPL.Close, ...)
TRADING_DAYS_PER_YEAR = 252      # standard constant for annualising volatility

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("financial-etl")


# ----------------------------------------------------------------------------
# 1. EXTRACT
# ----------------------------------------------------------------------------
def extract(source_url: str) -> pd.DataFrame:
    """Download the raw CSV over HTTP and return it as a DataFrame.

    Using `requests` (instead of letting pandas fetch the URL directly) lets us
    fail loudly with a clear message if the source is unreachable, rather than
    surfacing a cryptic stack trace.
    """
    log.info("Extracting data from: %s", source_url)
    try:
        resp = requests.get(source_url, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.error("Could not download the dataset: %s", exc)
        sys.exit(1)

    df = pd.read_csv(io.StringIO(resp.text))
    log.info("Extracted %d rows x %d columns", len(df), df.shape[1])
    return df


# ----------------------------------------------------------------------------
# 2. TRANSFORM
# ----------------------------------------------------------------------------
def transform(raw: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all transformation rules and return (daily_df, monthly_df)."""

    # ---- RULE 1: Select & rename columns, then convert data types -----------
    # The source prefixes price columns with the ticker (e.g. "AAPL.Close").
    # We keep only the canonical OHLCV + adjusted-close columns, give them
    # simple snake_case names, parse the Date as a real datetime, coerce every
    # price/volume field to a numeric dtype, sort chronologically, and index by
    # date so that time-series operations (rolling, resample) work correctly.
    rename_map = {
        "Date": "date",
        f"{ticker}.Open": "open",
        f"{ticker}.High": "high",
        f"{ticker}.Low": "low",
        f"{ticker}.Close": "close",
        f"{ticker}.Volume": "volume",
        f"{ticker}.Adjusted": "adj_close",
    }
    missing = [c for c in rename_map if c not in raw.columns]
    if missing:
        log.error("Source is missing expected columns: %s", missing)
        sys.exit(1)

    df = raw[list(rename_map)].rename(columns=rename_map)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")          # text -> datetime
    price_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    df[price_cols] = df[price_cols].apply(pd.to_numeric, errors="coerce")  # -> numeric
    df = df.dropna(subset=["date"]).sort_values("date").set_index("date")
    log.info("Rule 1 (types): parsed dates and coerced %d numeric columns",
             len(price_cols))

    # ---- RULE 2: Handle missing values --------------------------------------
    # Stock data only exists on trading days. We reindex onto a continuous
    # business-day calendar so market holidays surface as gaps, then forward-fill
    # prices (the last known price carries over) and set volume to 0 on those
    # non-trading days. Finally we drop any leading rows that still have no data.
    full_calendar = pd.date_range(df.index.min(), df.index.max(), freq="B")
    before = len(df)
    df = df.reindex(full_calendar)
    filled = int(df["close"].isna().sum())
    df[["open", "high", "low", "close", "adj_close"]] = (
        df[["open", "high", "low", "close", "adj_close"]].ffill()
    )
    df["volume"] = df["volume"].fillna(0)
    df = df.dropna(subset=["close"])           # drop any still-empty leading rows
    df.index.name = "date"
    log.info("Rule 2 (missing values): added %d business days, forward-filled "
             "%d non-trading gaps", len(df) - before, filled)

    # ---- RULE 3: Derive new financial metrics -------------------------------
    # Percentage and log daily returns, two simple moving averages, a 30-day
    # annualised volatility, and the intraday trading range as a % of close.
    df["daily_return_pct"] = df["close"].pct_change() * 100
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    df["ma_7"] = df["close"].rolling(window=7).mean()
    df["ma_30"] = df["close"].rolling(window=30).mean()
    df["volatility_30d_annual_pct"] = (
        df["daily_return_pct"].rolling(window=30).std()
        * np.sqrt(TRADING_DAYS_PER_YEAR)
    )
    df["daily_range_pct"] = (df["high"] - df["low"]) / df["close"] * 100
    log.info("Rule 3 (derived metrics): added returns, MA-7, MA-30, "
             "30d volatility, daily range")

    # ---- RULE 4: Tidy formatting / rounding ---------------------------------
    # Round derived float metrics for readability; keep volume as an integer.
    round_cols = ["daily_return_pct", "log_return", "ma_7", "ma_30",
                  "volatility_30d_annual_pct", "daily_range_pct"]
    df[round_cols] = df[round_cols].round(4)
    df["volume"] = df["volume"].astype("int64")
    log.info("Rule 4 (formatting): rounded metrics and cast volume to int")

    # ---- RULE 5: Aggregate by period (monthly) ------------------------------
    # Roll the daily series up to a monthly summary: last close of the month,
    # the month's total volume, the month-over-month return, and the average
    # 30-day volatility observed during the month.
    monthly = df.resample("ME").agg(
        month_end_close=("close", "last"),
        total_volume=("volume", "sum"),
        avg_volatility_pct=("volatility_30d_annual_pct", "mean"),
    )
    monthly["monthly_return_pct"] = (monthly["month_end_close"].pct_change() * 100)
    monthly = monthly.round({"month_end_close": 2,
                             "avg_volatility_pct": 4,
                             "monthly_return_pct": 4})
    log.info("Rule 5 (aggregation): rolled %d daily rows up to %d monthly rows",
             len(df), len(monthly))

    return df, monthly


# ----------------------------------------------------------------------------
# 3. LOAD
# ----------------------------------------------------------------------------
def load(daily: pd.DataFrame, monthly: pd.DataFrame, out_dir: Path,
         ticker: str) -> None:
    """Write the transformed frames to CSV files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    daily_path = out_dir / f"{ticker.lower()}_transformed_daily.csv"
    monthly_path = out_dir / f"{ticker.lower()}_monthly_summary.csv"
    daily.to_csv(daily_path)
    monthly.to_csv(monthly_path)
    log.info("Wrote daily output   -> %s (%d rows)", daily_path, len(daily))
    log.info("Wrote monthly summary -> %s (%d rows)", monthly_path, len(monthly))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ETL pipeline for a public financial (AAPL OHLCV) dataset."
    )
    parser.add_argument("--source-url", default=DEFAULT_SOURCE_URL,
                        help="HTTP(S) URL of the source CSV.")
    parser.add_argument("--ticker", default=DEFAULT_TICKER,
                        help="Column prefix / ticker symbol in the source file.")
    parser.add_argument("--output-dir", default="output",
                        help="Directory for the transformed CSV outputs.")
    args = parser.parse_args()

    daily, monthly = transform(extract(args.source_url), args.ticker)
    load(daily, monthly, Path(args.output_dir), args.ticker)

    # Friendly console preview so a single run visibly produces results.
    print("\n=== Daily output (first 3 rows) ===")
    print(daily.head(3).to_string())
    print("\n=== Monthly summary (first 5 rows) ===")
    print(monthly.head(5).to_string())
    log.info("Done.")


if __name__ == "__main__":
    main()
