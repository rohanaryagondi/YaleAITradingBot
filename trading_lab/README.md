````markdown
# Trading Lab – Experiment Runner

This project provides a small, single-file backtesting “experiment runner” for quickly testing simple trading strategies
on daily price data from Yahoo Finance. The main script, `experiment_runner.py`, loads historical data for a single 
ticker, generates trading signals using one of several strategies (e.g. buy-and-hold or “price above N days ago”), runs
a basic backtest, and prints summary performance metrics plus an equity-curve plot.

To run it from the terminal, do:
```bash
cd trading_lab
python experiment_runner.py
````

When you run the script, it will:

* Execute a baseline experiment defined by the `config` dict at the bottom of `experiment_runner.py` (including plotting
the equity curve), and
* Run both a parameter sweep over `lookback_days` and a multi-strategy comparison on the same ticker/date range.

Outputs are saved in the `results/` folder as CSV files:

* `{experiment_name}_lookback_sweep.csv` – performance for different `lookback_days` for the “price_above_n_days_ago” strategy.
* `{experiment_name}_strategy_comparison.csv` – side-by-side comparison of multiple strategies (buy-and-hold and several
“price above N days ago” variants).

To change the basic experiment (ticker, date range, initial capital, or default `lookback_days`), edit the `config` 
dictionary at the bottom of `experiment_runner.py` and run the script again. To plug in a new strategy, you 
(1) add a new `generate_signals_*` function that returns a Series of positions indexed by date, 
(2) extend `generate_signals_for_config` with a new `strategy_name` branch that calls your function (and any needed params),
(3) set `config["strategy_name"]` to that new name so the experiment runner uses your strategy.

```
```

