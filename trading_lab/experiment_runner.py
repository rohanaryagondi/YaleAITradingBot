"""
experiment_runner.py

Version 0.2: A tiny, end-to-end backtest pipeline in a single file,
now with a simple parameter sweep over lookback_days.

Pipeline:
  1. Load daily price data for a single ticker from Yahoo Finance.
  2. Generate simple long-only signals:
       - long (1) if today's close > close N days ago, else flat (0).
  3. Run a minimal backtest (no costs, no leverage).
  4. Compute a couple of basic performance stats.
  5. Plot the equity curve (optional).
  6. Sweep over multiple lookback_days values and save a comparison table.
"""

from __future__ import annotations

import os
from typing import List

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

try:
    import yfinance as yf
except ImportError as e:
    raise ImportError(
        "This script requires the 'yfinance' package. "
        "Install it with: pip install yfinance"
    ) from e


# ---------------------------------------------------------------------
# 1. Data loading
# ---------------------------------------------------------------------
def load_price_data(
        ticker: str,
        start_date: str,
        end_date: str,
) -> pd.DataFrame:
    """
    Download daily price data for the given ticker using yfinance.

    Parameters
    ----------
    ticker : str
        Ticker symbol (e.g., 'AAPL').
    start_date : str
        Start date in 'YYYY-MM-DD' format.
    end_date : str
        End date in 'YYYY-MM-DD' format.

    Returns
    -------
    pd.DataFrame
        DataFrame with a DatetimeIndex and columns:
        ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume'].

    Notes
    -----
    - This version uses Yahoo Finance via yfinance.
    - It is written to be easy to extend later to other data sources
      (e.g., local CSV files).
    """
    df = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        progress=False,
        auto_adjust=False,  # keep 'Adj Close' separate
    )

    if df.empty:
        raise ValueError(
            f"No data returned for ticker {ticker} between {start_date} and {end_date}."
        )

    # Ensure we have a DatetimeIndex and that it's sorted
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    # Optional: enforce a consistent set of columns (if you want to be strict)
    expected_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Downloaded data is missing expected columns: {missing}. "
            f"Got columns: {list(df.columns)}"
        )

    return df[expected_cols]


# ---------------------------------------------------------------------
# 2. Simple strategy: long if price > price N days ago
# ---------------------------------------------------------------------
def generate_signals_price_above_n_days_ago(
        price_data: pd.DataFrame,
        lookback_days: int,
) -> pd.Series:
    """
    Generate long-only signals based on price N days ago.

    Rule:
      - If today's close price is greater than the close price `lookback_days`
        ago, be long (1).
      - Otherwise be flat (0).

    Parameters
    ----------
    price_data : pd.DataFrame
        DataFrame with at least a 'Close' column and a DatetimeIndex.
    lookback_days : int
        Lookback window (in trading days, not calendar days).

    Returns
    -------
    pd.Series
        Series of target positions (0 or 1), indexed by date.
        1 = long, 0 = flat.

    Notes
    -----
    - The first `lookback_days` rows will have no "N days ago" comparison,
      so we default them to 0 (flat).
    """
    close = price_data["Close"]

    # Price `N` days ago
    past_close = close.shift(lookback_days)

    # Condition where today's close > past_close
    condition = close > past_close

    # For the first `lookback_days` rows, past_close is NaN -> condition is NaN.
    # We treat NaN as False (flat).
    signals = condition.fillna(False).astype(int)

    signals.name = "position_signal"
    return signals


# ---------------------------------------------------------------------
# 3. Minimal backtest
# ---------------------------------------------------------------------
def backtest(
        price_data: pd.DataFrame,
        signals: pd.Series,
        initial_capital: float = 10_000.0,
) -> pd.DataFrame:
    """
    Given daily close prices and desired positions (0 or 1),
    compute daily strategy returns and an equity curve.

    Parameters
    ----------
    price_data : pd.DataFrame
        DataFrame with at least a 'Close' column and a DatetimeIndex.
    signals : pd.Series
        Series of target positions (0 or 1), indexed by date.
        This represents the *desired* position for each day.
    initial_capital : float, optional
        Starting portfolio value. Default is 10,000.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
          - 'Close'           : daily close price
          - 'position'        : position actually used for returns (lagged)
          - 'daily_return'    : raw asset daily return (Close pct change)
          - 'strategy_return' : daily strategy return = position * daily_return
          - 'equity_curve'    : cumulative equity over time

    Notes
    -----
    - We apply a one-day lag to signals to avoid lookahead bias:
        position_today = signal_yesterday
      That is, you decide at the close of day t-1 what to hold on day t.
    - We assume:
        * No transaction costs
        * No leverage
        * All capital invested when position = 1, otherwise 0.
    """
    df = pd.DataFrame(index=price_data.index.copy())
    df["Close"] = price_data["Close"]

    # Daily percentage returns of the asset
    df["daily_return"] = df["Close"].pct_change().fillna(0.0)

    # Position used to generate returns: lag the signals by 1 day
    # (position on day t is yesterday's signal).
    position = signals.shift(1).fillna(0).astype(float)
    position.name = "position"
    df["position"] = position

    # Strategy daily returns
    df["strategy_return"] = df["position"] * df["daily_return"]

    # Equity curve: start from initial_capital and grow by strategy returns
    df["equity_curve"] = initial_capital * (1.0 + df["strategy_return"]).cumprod()

    return df


# ---------------------------------------------------------------------
# 4. Summary stats
# ---------------------------------------------------------------------
def summarize_results(equity_df: pd.DataFrame) -> dict:
    """
    Compute a few basic metrics from the equity curve:
      - total_return (final equity / initial_equity - 1)
      - max_drawdown (as a fraction, e.g. -0.25 for -25%)

    Parameters
    ----------
    equity_df : pd.DataFrame
        Backtest result DataFrame that includes an 'equity_curve' column.

    Returns
    -------
    dict
        Dictionary with summary metrics.
    """
    equity = equity_df["equity_curve"].astype(float)

    if equity.empty:
        raise ValueError("Equity DataFrame is empty; cannot summarize results.")

    initial_equity = equity.iloc[0]
    final_equity = equity.iloc[-1]

    # Total return over the period
    total_return = final_equity / initial_equity - 1.0

    # Max drawdown
    # For each point in time, compute the running max of the equity.
    running_max = equity.cummax()
    # Drawdown is equity / running_max - 1 (<= 0)
    drawdown = equity / running_max - 1.0
    max_drawdown = drawdown.min()

    summary = {
        "initial_equity": float(initial_equity),
        "final_equity": float(final_equity),
        "total_return": float(total_return),
        "max_drawdown": float(max_drawdown),
    }
    return summary


# ---------------------------------------------------------------------
# 5. Plotting
# ---------------------------------------------------------------------
def plot_equity_curve(equity_df: pd.DataFrame, title: str = "") -> None:
    """
    Plot the equity curve using matplotlib.

    Parameters
    ----------
    equity_df : pd.DataFrame
        Backtest result DataFrame that includes an 'equity_curve' column.
    title : str, optional
        Title for the plot. If empty, a default title is used.
    """
    if "equity_curve" not in equity_df.columns:
        raise ValueError("equity_df must contain an 'equity_curve' column.")

    plt.figure(figsize=(10, 5))
    plt.plot(equity_df.index, equity_df["equity_curve"], label="Equity Curve")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.title(title or "Equity Curve")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# 6. Orchestration (single experiment)
# ---------------------------------------------------------------------
def run_experiment(
        config: dict,
        plot: bool = True,
        verbose: bool = True,
) -> dict:
    """
    Orchestrate a single experiment:
      1. Load price data.
      2. Generate signals using the simple strategy.
      3. Run the backtest.
      4. Summarize results.
      5. Plot the equity curve (optional).

    Parameters
    ----------
    config : dict
        Dictionary containing experiment settings. Expected keys:
          - 'name'
          - 'ticker'
          - 'start_date'
          - 'end_date'
          - 'data_source'      (currently only 'yfinance' is supported)
          - 'initial_capital'
          - 'lookback_days'
    plot : bool, optional
        If True, plot the equity curve. Default is True.
    verbose : bool, optional
        If True, print progress and summary metrics. Default is True.

    Returns
    -------
    dict
        A dictionary containing:
          - 'config'    : the config dict used
          - 'equity_df' : backtest result DataFrame
          - 'summary'   : summary metrics dict
    """
    name = config.get("name", "unnamed_experiment")
    ticker = config["ticker"]
    start_date = config["start_date"]
    end_date = config["end_date"]
    initial_capital = config.get("initial_capital", 10_000.0)
    lookback_days = config.get("lookback_days", 10)

    if verbose:
        print(f"Running experiment: {name}")
        print(f"Ticker: {ticker}")
        print(f"Date range: {start_date} to {end_date}")
        print(f"Initial capital: {initial_capital:.2f}")
        print(f"Strategy: long if Close > Close {lookback_days} days ago")
        print("-" * 60)

    # 1. Load price data
    if verbose:
        print("Loading price data...")
    price_data = load_price_data(ticker, start_date, end_date)
    if verbose:
        print(f"Loaded {len(price_data)} rows of price data.")

    # 2. Generate signals
    if verbose:
        print("Generating signals...")
    signals = generate_signals_price_above_n_days_ago(
        price_data=price_data,
        lookback_days=lookback_days,
    )

    # 3. Backtest
    if verbose:
        print("Running backtest...")
    equity_df = backtest(
        price_data=price_data,
        signals=signals,
        initial_capital=initial_capital,
    )

    # 4. Summarize results
    if verbose:
        print("Summarizing results...")
    summary = summarize_results(equity_df)

    if verbose:
        # Pretty-print summary
        print("-" * 60)
        print("Summary metrics:")
        print(f"  Initial equity : {summary['initial_equity']:.2f}")
        print(f"  Final equity   : {summary['final_equity']:.2f}")
        print(f"  Total return   : {summary['total_return']:.2%}")
        print(f"  Max drawdown   : {summary['max_drawdown']:.2%}")
        print("-" * 60)

    # 5. Plot equity curve (if requested)
    if plot:
        plot_title = f"Equity Curve - {name} ({ticker})"
        plot_equity_curve(equity_df, title=plot_title)

    results = {
        "config": config,
        "equity_df": equity_df,
        "summary": summary,
    }
    return results


# ---------------------------------------------------------------------
# 7. Parameter sweep over lookback_days
# ---------------------------------------------------------------------
def sweep_lookback_values(
        base_config: dict,
        lookback_values: List[int],
) -> pd.DataFrame:
    """
    For each lookback_days in lookback_values:
      - copy base_config
      - set cfg['lookback_days'] = that value
      - call run_experiment(cfg, plot=False, verbose=False)
      - collect the summary metrics plus the lookback_days

    Return a DataFrame where each row is one lookback setting and
    columns include:
      ['lookback_days', 'initial_equity', 'final_equity',
       'total_return', 'max_drawdown'].
    """
    rows = []

    for lb in lookback_values:
        cfg = dict(base_config)  # shallow copy to avoid mutating base_config
        cfg["lookback_days"] = lb

        res = run_experiment(cfg, plot=False, verbose=False)
        summary = res["summary"]

        row = {"lookback_days": lb}
        row.update(summary)
        rows.append(row)

    df = pd.DataFrame(rows)

    # Sort by total_return descending for nicer viewing
    if not df.empty and "total_return" in df.columns:
        df = df.sort_values("total_return", ascending=False).reset_index(drop=True)

    return df


# ---------------------------------------------------------------------
# 8. Save sweep results
# ---------------------------------------------------------------------
def save_sweep_results(
        df: pd.DataFrame,
        experiment_name: str,
        results_root: str = "results",
) -> str:
    """
    Save the parameter sweep DataFrame as a CSV in the results folder.
    Example path: results/{experiment_name}_lookback_sweep.csv

    Parameters
    ----------
    df : pd.DataFrame
        Parameter sweep DataFrame.
    experiment_name : str
        Name of the base experiment (used in the filename).
    results_root : str, optional
        Root folder where results are stored. Default is 'results'.

    Returns
    -------
    str
        Full path to the saved CSV file.
    """
    os.makedirs(results_root, exist_ok=True)

    filename = f"{experiment_name}_lookback_sweep.csv"
    filepath = os.path.join(results_root, filename)

    df.to_csv(filepath, index=False)

    return filepath


# ---------------------------------------------------------------------
# 9. Simple config for Version 0.2
# ---------------------------------------------------------------------
config = {
    "name": "v0_buy_if_price_above_10_days_ago",
    "ticker": "AAPL",
    "start_date": "2020-01-01",
    "end_date": "2024-01-01",
    "data_source": "yfinance",  # reserved for future extension
    "initial_capital": 10_000.0,
    "lookback_days": 10,
}


if __name__ == "__main__":
    # 1) Run a single baseline experiment (with plotting and verbose output)
    results = run_experiment(config)

    # 2) Run a small parameter sweep over lookback_days (no plots, silent)
    lookbacks_to_test = [5, 10, 20, 50]
    sweep_df = sweep_lookback_values(config, lookbacks_to_test)

    print("\nParameter sweep over lookback_days:")
    print(sweep_df)

    # 3) Save the sweep results to the results/ folder
    csv_path = save_sweep_results(
        sweep_df,
        experiment_name=config["name"],
    )
    print(f"\nSaved parameter sweep results to: {csv_path}")
