# Taiwan Stock Quant Scanner — Phase 1 Core Foundation

Core data pipeline, strategy contract, and strict no-look-ahead backtest engine for Taiwan equities (TWSE `.TW` & TPEx `.TWO`).

## Project Structure

- `requirements.txt` — Python package dependencies (`streamlit`, `yfinance`, `pandas`, `numpy`, `plotly`, `requests`, `pytest`)
- `data_loader.py` — 30-stock default Taiwan liquidity pool, yfinance OHLCV fetcher, FinMind institutional chips fetcher with offline fallback, moving-average/turnover precomputation, and 3600s TTL local cache (`.cache/`)
- `strategies/base.py` — `BaseStrategy` abstract class enforcing the 16-column input contract (`REQUIRED_INPUT_COLUMNS`) and 5-column signal contract (`REQUIRED_SIGNAL_COLUMNS`)
- `strategies/sample_ma.py` — `SampleMAStrategy` baseline causal 5MA/20MA crossover strategy
- `backtest_engine.py` — `get_tw_tick_size`, `BacktestConfig`, `BacktestMetrics`, `BacktestResult`, `run_backtest`, and `calculate_position_size`
- `tests/test_pipeline.py` — Pytest verification suite

## Standardized 16-Column DataFrame Contract

```python
STANDARD_COLUMNS = [
    "date", "open", "high", "low", "close", "volume",
    "foreign_net", "trust_net", "dealer_net",
    "ma5", "ma20", "ema20", "ma50", "ma150", "ma200",
    "avg_turnover_20d",
]
```

## Standardized 5-Column Signal Contract

```python
REQUIRED_SIGNAL_COLUMNS = [
    "entry_signal",    # bool
    "entry_price",     # float
    "stop_loss",       # float
    "take_profit_2r",  # float
    "exit_signal",     # bool
]
```

## Running Tests

```bash
python3 -m pip install -r /home/antigravity/requirements.txt
pytest /home/antigravity/tests/test_pipeline.py -v
```
