"""Phase 1 core foundation verification suite."""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from backtest_engine import (
    BacktestConfig,
    BacktestMetrics,
    BacktestResult,
    calculate_position_size,
    get_tw_tick_size,
    run_backtest,
)
from data_loader import (
    CACHE_DIR,
    DEFAULT_STOCK_POOL,
    STANDARD_COLUMNS,
    get_stock_pool,
    load_stock_data,
)
from strategies import (
    REQUIRED_INPUT_COLUMNS,
    REQUIRED_SIGNAL_COLUMNS,
    BaseStrategy,
    SampleMAStrategy,
)


def _make_synthetic_df(n: int = 260, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic 16-column DataFrame for deterministic engine tests."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)
    # Create alternating trend waves so 5MA/20MA crosses multiple times
    t = np.linspace(0, 6 * np.pi, n)
    drift = 100.0 + 0.15 * np.arange(n) + 12.0 * np.sin(t)
    noise = rng.normal(0.0, 0.8, size=n)
    close = np.maximum(10.0, drift + noise)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + rng.uniform(0.2, 1.5, size=n)
    low = np.minimum(open_, close) - rng.uniform(0.2, 1.5, size=n)
    volume = rng.integers(1_000_000, 10_000_000, size=n).astype(float)

    df = pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "foreign_net": rng.normal(0, 100_000, size=n),
            "trust_net": rng.normal(0, 50_000, size=n),
            "dealer_net": rng.normal(0, 20_000, size=n),
        }
    )
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["ma150"] = df["close"].rolling(150).mean()
    df["ma200"] = df["close"].rolling(200).mean()
    df["avg_turnover_20d"] = (df["close"] * df["volume"]).rolling(20, min_periods=1).mean()
    df = df[STANDARD_COLUMNS].reset_index(drop=True)
    df.attrs["chips_offline"] = False
    return df


# ---------------------------------------------------------------------------
# Stock pool & live data loader tests
# ---------------------------------------------------------------------------


def test_default_stock_pool_contract() -> None:
    assert len(DEFAULT_STOCK_POOL) == 30
    required_keys = {"symbol", "name", "market", "has_stock_futures", "sector"}
    symbols = set()
    for item in DEFAULT_STOCK_POOL:
        assert required_keys.issubset(item.keys())
        assert item["market"] in ("TW", "TWO")
        assert isinstance(item["has_stock_futures"], bool)
        symbols.add(item["symbol"])
    for core in ("2330", "2317", "2454", "2382", "3231", "2308", "2603", "2303"):
        assert core in symbols

    extended = get_stock_pool(extra_symbols=["2330", "9999", "3293.TWO"])
    ext_map = {x["symbol"]: x for x in extended}
    assert len(extended) == 32
    assert ext_map["9999"]["market"] == "TW"
    assert ext_map["3293"]["market"] == "TWO"


@pytest.mark.parametrize("symbol", ["2330", "2317", "2454"])
def test_live_data_loading_and_16_column_contract(symbol: str) -> None:
    df = load_stock_data(symbol, period="2y", use_cache=True)
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == STANDARD_COLUMNS
    assert len(df.columns) == 16
    assert len(df) > 200
    assert df["date"].is_monotonic_increasing
    assert df["date"].dt.tz is None
    assert df.index.equals(pd.RangeIndex(len(df)))
    assert not df[["open", "high", "low", "close", "volume", "avg_turnover_20d"]].isna().any().any()
    assert "chips_offline" in df.attrs
    assert isinstance(df.attrs["chips_offline"], bool)


def test_local_cache_roundtrip_preserves_attrs() -> None:
    df1 = load_stock_data("2330", period="2y", use_cache=True, force_chips_offline=True)
    assert df1.attrs["chips_offline"] is True
    cache_files = list(CACHE_DIR.glob("2330_*_offline.pkl"))
    assert len(cache_files) >= 1

    # Second call should load from cache without calling yfinance
    with patch("data_loader._download_yf_ohlcv", side_effect=AssertionError("Should hit cache!")):
        df2 = load_stock_data("2330", period="2y", use_cache=True, force_chips_offline=True)
    assert list(df2.columns) == STANDARD_COLUMNS
    assert df2.attrs["chips_offline"] is True
    pd.testing.assert_frame_equal(df1, df2)


def test_chips_offline_graceful_degradation() -> None:
    # 1. Explicit force_chips_offline=True
    df_off = load_stock_data("2330", period="1y", use_cache=False, force_chips_offline=True)
    assert df_off.attrs["chips_offline"] is True
    assert (df_off["foreign_net"] == 0.0).all()
    assert (df_off["trust_net"] == 0.0).all()
    assert (df_off["dealer_net"] == 0.0).all()

    # 2. Simulated FinMind timeout/network error must never raise
    with patch("data_loader.requests.get", side_effect=RuntimeError("Simulated FinMind outage")):
        df_err = load_stock_data("2330", period="1y", use_cache=False, force_chips_offline=False)
    assert df_err.attrs["chips_offline"] is True
    assert (df_err["foreign_net"] == 0.0).all()
    assert (df_err["trust_net"] == 0.0).all()
    assert (df_err["dealer_net"] == 0.0).all()


# ---------------------------------------------------------------------------
# Strategy contract & prefix invariance (no look-ahead) tests
# ---------------------------------------------------------------------------


def test_sample_ma_strategy_contract_and_prefix_invariance() -> None:
    assert REQUIRED_INPUT_COLUMNS == STANDARD_COLUMNS
    df = _make_synthetic_df(260)
    strategy = SampleMAStrategy()
    assert isinstance(strategy, BaseStrategy)

    signals = strategy.run(df)
    assert list(signals.columns) == REQUIRED_SIGNAL_COLUMNS
    assert signals.index.equals(df.index)
    assert signals["entry_signal"].dtype == bool
    assert signals["exit_signal"].dtype == bool
    assert np.issubdtype(signals["entry_price"].dtype, np.floating)
    assert np.issubdtype(signals["stop_loss"].dtype, np.floating)
    assert np.issubdtype(signals["take_profit_2r"].dtype, np.floating)
    assert signals["entry_signal"].any()

    # Prefix invariance: signals on first k bars must match full run's first k bars identically
    for k in (60, 120, 180, 220):
        sub_signals = strategy.run(df.iloc[:k].copy())
        pd.testing.assert_frame_equal(sub_signals, signals.iloc[:k])


# ---------------------------------------------------------------------------
# Backtest engine, strict no-look-ahead, tick size, and position sizing tests
# ---------------------------------------------------------------------------


def test_tw_tick_size_schedule() -> None:
    assert get_tw_tick_size(5.0) == 0.01
    assert get_tw_tick_size(9.99) == 0.01
    assert get_tw_tick_size(10.0) == 0.05
    assert get_tw_tick_size(49.95) == 0.05
    assert get_tw_tick_size(50.0) == 0.1
    assert get_tw_tick_size(99.9) == 0.1
    assert get_tw_tick_size(100.0) == 0.5
    assert get_tw_tick_size(499.5) == 0.5
    assert get_tw_tick_size(500.0) == 1.0
    assert get_tw_tick_size(999.0) == 1.0
    assert get_tw_tick_size(1000.0) == 5.0
    assert get_tw_tick_size(1500.0) == 5.0
    with pytest.raises(ValueError):
        get_tw_tick_size(0.0)


def test_calculate_position_size() -> None:
    res = calculate_position_size(
        capital=1_000_000.0,
        risk_pct=0.01,
        entry_price=100.0,
        stop_loss=95.0,
    )
    assert res["max_risk_budget"] == pytest.approx(10_000.0)
    assert res["risk_per_share"] == pytest.approx(5.0)
    assert res["shares"] == 2000
    assert res["lots"] == 2
    assert res["odd_shares"] == 0
    assert res["position_value"] == pytest.approx(200_000.0)
    assert res["risk_amount"] == pytest.approx(10_000.0)

    # Odd shares case & capital cap check
    res2 = calculate_position_size(
        capital=100_000.0,
        risk_pct=0.05,
        entry_price=100.0,
        stop_loss=99.0,
    )
    # Risk allows 5000 shares, but capital only allows 1000 shares
    assert res2["shares"] == 1000
    assert res2["lots"] == 1
    assert res2["odd_shares"] == 0

    with pytest.raises(ValueError):
        calculate_position_size(1_000_000.0, 0.01, 100.0, 100.0)


def test_backtest_execution_and_no_lookahead() -> None:
    df = _make_synthetic_df(260)
    strategy = SampleMAStrategy()
    cfg = BacktestConfig(initial_capital=1_000_000.0, entry_mode="open")
    result = run_backtest(df, strategy, cfg)

    assert isinstance(result, BacktestResult)
    assert isinstance(result.metrics, BacktestMetrics)
    assert len(result.equity_curve) == len(df)
    assert result.total_trades > 0
    assert 0.0 <= result.win_rate <= 1.0
    assert result.max_drawdown >= 0.0
    assert math.isfinite(result.total_return)

    # Strict no-look-ahead: every trade must enter strictly AFTER its signal_date
    for _, trade in result.trades.iterrows():
        assert pd.Timestamp(trade["entry_date"]) > pd.Timestamp(trade["signal_date"])
        assert pd.Timestamp(trade["exit_date"]) >= pd.Timestamp(trade["entry_date"])
        assert trade["fees"] > 0.0


def test_backtest_partial_tp_and_trigger_mode() -> None:
    """Verify trigger entry mode, 2R partial take-profit, and EMA20 trailing exit."""
    n = 30
    dates = pd.bdate_range("2025-01-02", periods=n)
    df = pd.DataFrame(
        {
            "date": dates,
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": [2_000_000.0] * n,
            "foreign_net": [0.0] * n,
            "trust_net": [0.0] * n,
            "dealer_net": [0.0] * n,
            "ma5": [100.0] * n,
            "ma20": [100.0] * n,
            "ema20": [100.0] * n,
            "ma50": [100.0] * n,
            "ma150": [100.0] * n,
            "ma200": [100.0] * n,
            "avg_turnover_20d": [200_000_000.0] * n,
        }
    )
    # Bar 5: signal with entry_price=102, stop_loss=97, take_profit_2r=112
    # Bar 6: triggers intraday at 102 (open=100, low=100, high=103, close=102.5)
    df.loc[6, ["open", "high", "low", "close"]] = [100.0, 103.0, 100.0, 102.5]
    # Bar 7: rallies through 2R (112) -> partial TP 50% at 112
    df.loc[7, ["open", "high", "low", "close", "ema20"]] = [104.0, 113.0, 103.5, 111.0, 105.0]
    # Bar 8: closes below ema20 -> schedules trailing exit for bar 9 open
    df.loc[8, ["open", "high", "low", "close", "ema20"]] = [110.0, 110.5, 104.0, 104.5, 106.0]
    # Bar 9: opens at 104.0 -> remaining 50% exits at open
    df.loc[9, ["open", "high", "low", "close", "ema20"]] = [104.0, 105.0, 103.0, 104.0, 105.5]

    class SingleSignalStrategy(BaseStrategy):
        name = "SingleSignal"
        description = "Deterministic single-signal test strategy."

        def generate_signals(self, frame: pd.DataFrame) -> pd.DataFrame:
            sig = self.empty_signals(frame)
            sig.loc[5, "entry_signal"] = True
            sig.loc[5, "entry_price"] = 102.0
            sig.loc[5, "stop_loss"] = 97.0
            sig.loc[5, "take_profit_2r"] = 112.0
            return sig

    cfg = BacktestConfig(
        initial_capital=1_000_000.0,
        risk_per_trade=0.01,
        partial_tp_ratio=0.5,
        use_ema20_trailing=True,
        entry_mode="trigger",
    )
    res = run_backtest(df, SingleSignalStrategy(), cfg)
    assert res.total_trades == 1
    trade = res.trades.iloc[0]
    assert pd.Timestamp(trade["signal_date"]) == dates[5]
    assert pd.Timestamp(trade["entry_date"]) == dates[6]
    assert pd.Timestamp(trade["exit_date"]) == dates[9]
    assert trade["entry_price"] == pytest.approx(102.0)
    assert bool(trade["partial_tp_taken"]) is True
    assert trade["exit_reason"] == "ema20_trailing"
    assert trade["exit_price"] == pytest.approx((112.0 + 104.0) / 2.0)
    assert trade["net_pnl"] > 0.0


# ---------------------------------------------------------------------------
# Phase 2: VCP / Pullback / Chips strategies (network-free synthetic data)
# ---------------------------------------------------------------------------

from strategies.chips import ChipsResonanceStrategy  # noqa: E402
from strategies.pullback import PullbackStrategy, rank_by_liquidity  # noqa: E402
from strategies.vcp import VCPStrategy  # noqa: E402

PHASE2_SYMBOLS = ["2330", "2317", "2454", "2382", "2308"]
STRATEGY_FACTORIES = {
    "vcp": VCPStrategy,
    "pullback": PullbackStrategy,
    "chips": ChipsResonanceStrategy,
}


def _recompute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ma50"] = df["close"].rolling(50).mean()
    df["ma150"] = df["close"].rolling(150).mean()
    df["ma200"] = df["close"].rolling(200).mean()
    df["avg_turnover_20d"] = (df["close"] * df["volume"]).rolling(20, min_periods=1).mean()
    return df


def _make_symbol_df(symbol: str, n: int = 420) -> pd.DataFrame:
    """Uptrending, volatile synthetic series with persistent institutional buying waves."""
    seed = int(symbol)
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n)
    rets = rng.normal(0.0012, 0.018, size=n)
    # occasional large red-candle style jumps
    jumps = rng.random(n) < 0.04
    rets[jumps] += rng.uniform(0.04, 0.08, size=int(jumps.sum()))
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.0, 0.01, size=n))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.0, 0.01, size=n))
    volume = rng.integers(1_000_000, 8_000_000, size=n).astype(float)
    volume[jumps] *= 2.5
    wave = np.sin(np.linspace(0, 10 * np.pi, n))
    df = pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "foreign_net": np.where(wave > -0.2, 1.0, -1.0) * rng.uniform(1e4, 1e5, size=n),
            "trust_net": np.where(wave > 0.2, 1.0, -1.0) * rng.uniform(1e3, 5e4, size=n),
            "dealer_net": rng.normal(0, 2e4, size=n),
        }
    )
    df = _recompute_indicators(df)[STANDARD_COLUMNS].reset_index(drop=True)
    df.attrs["chips_offline"] = False
    return df


def _assert_signal_contract(sig: pd.DataFrame, df: pd.DataFrame) -> None:
    assert list(sig.columns) == REQUIRED_SIGNAL_COLUMNS
    assert sig.index.equals(df.index)
    assert sig["entry_signal"].dtype == bool
    assert sig["exit_signal"].dtype == bool
    for col in ("entry_price", "stop_loss", "take_profit_2r"):
        assert np.issubdtype(sig[col].dtype, np.floating)
    e = sig[sig["entry_signal"]]
    if len(e):
        assert np.isfinite(e[["entry_price", "stop_loss", "take_profit_2r"]].to_numpy()).all()
        assert (e["stop_loss"] > 0).all()
        assert (e["stop_loss"] < e["entry_price"]).all()
        assert (e["entry_price"] < e["take_profit_2r"]).all()


@pytest.mark.parametrize("name", list(STRATEGY_FACTORIES))
@pytest.mark.parametrize("symbol", PHASE2_SYMBOLS)
def test_phase2_strategy_contract_and_prefix_invariance(name: str, symbol: str) -> None:
    df = _make_symbol_df(symbol)
    strat = STRATEGY_FACTORIES[name]()
    assert isinstance(strat, BaseStrategy)
    sig = strat.run(df)
    _assert_signal_contract(sig, df)
    # strict no-look-ahead: truncating the future must not change past signals
    for k in (60, 130, 205, 260, 330, 400):
        sub = strat.run(df.iloc[:k].copy())
        pd.testing.assert_frame_equal(sub, sig.iloc[:k], check_freq=False)


@pytest.mark.parametrize("name", list(STRATEGY_FACTORIES))
def test_phase2_future_perturbation_does_not_change_past(name: str) -> None:
    df = _make_symbol_df("2330")
    strat = STRATEGY_FACTORIES[name]()
    base = strat.run(df)
    k = 300
    mutated = df.copy()
    rng = np.random.default_rng(7)
    for col in ("open", "high", "low", "close"):
        mutated.loc[k:, col] = mutated.loc[k:, col] * rng.uniform(0.5, 1.5, size=len(df) - k)
    mutated.loc[k:, "volume"] = 0.0
    mutated.loc[k:, ["foreign_net", "trust_net"]] = -1e6
    mutated = _recompute_indicators(mutated)
    mutated.attrs["chips_offline"] = False
    out = strat.run(mutated)
    pd.testing.assert_frame_equal(out.iloc[:k], base.iloc[:k], check_freq=False)


@pytest.mark.parametrize("name", list(STRATEGY_FACTORIES))
def test_phase2_empty_and_short_frames(name: str) -> None:
    strat = STRATEGY_FACTORIES[name]()
    df = _make_symbol_df("2330")
    empty = df.iloc[:0].copy()
    sig = strat.run(empty)
    assert len(sig) == 0
    assert list(sig.columns) == REQUIRED_SIGNAL_COLUMNS
    for n in (1, 2, 5, 19, 50):
        short = df.iloc[:n].copy()
        sig = strat.run(short)
        _assert_signal_contract(sig, short)


@pytest.mark.parametrize("name", list(STRATEGY_FACTORIES))
def test_phase2_nan_and_halt_bars_never_crash(name: str) -> None:
    strat = STRATEGY_FACTORIES[name]()
    df = _make_symbol_df("2317")
    bad = df.copy()
    bad.loc[100:110, "volume"] = 0.0  # trading halt
    bad.loc[150:155, ["open", "high", "low", "close"]] = np.nan
    bad.loc[200:203, ["ma20", "ema20", "ma50"]] = np.nan
    bad.loc[250:252, ["foreign_net", "trust_net", "dealer_net"]] = np.nan
    bad.attrs["chips_offline"] = False
    sig = strat.run(bad)
    _assert_signal_contract(sig, bad)
    # no entry may be emitted on a halted (zero-volume) or NaN-price bar
    entries = sig["entry_signal"]
    assert not entries[bad["volume"] == 0.0].any()
    assert not entries[bad["close"].isna()].any()


def test_phase2_chips_offline_returns_empty_signals() -> None:
    strat = ChipsResonanceStrategy()
    # (a) attrs flag
    df = _make_symbol_df("2330")
    df.attrs["chips_offline"] = True
    sig = strat.run(df)
    _assert_signal_contract(sig, df)
    assert not sig["entry_signal"].any()
    # (b) all-zero chips with flag False (detected from data)
    df2 = _make_symbol_df("2330")
    df2[["foreign_net", "trust_net", "dealer_net"]] = 0.0
    df2.attrs["chips_offline"] = False
    sig2 = strat.run(df2)
    _assert_signal_contract(sig2, df2)
    assert not sig2["entry_signal"].any()
    # (c) loader's forced-offline frame
    df3 = df2.copy()
    df3.attrs["chips_offline"] = True
    assert not strat.run(df3)["entry_signal"].any()


@pytest.mark.parametrize("name", ["vcp", "pullback"])
def test_phase2_price_strategies_work_with_chips_offline(name: str) -> None:
    df = _make_symbol_df("2454")
    df[["foreign_net", "trust_net", "dealer_net"]] = 0.0
    df.attrs["chips_offline"] = True
    sig = STRATEGY_FACTORIES[name]().run(df)
    _assert_signal_contract(sig, df)


def test_phase2_chips_strategy_fires_on_synthetic_resonance() -> None:
    n = 120
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 100.0 + 0.5 * np.arange(n)
    vol = np.full(n, 1_000_000.0)
    vol[-1] = 1_800_000.0  # mild expansion on last bar
    df = pd.DataFrame(
        {
            "date": dates,
            "open": close - 0.3,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": vol,
            "foreign_net": np.full(n, 50_000.0),
            "trust_net": np.full(n, 10_000.0),
            "dealer_net": np.zeros(n),
        }
    )
    df = _recompute_indicators(df)[STANDARD_COLUMNS]
    df.attrs["chips_offline"] = False
    sig = ChipsResonanceStrategy().run(df)
    _assert_signal_contract(sig, df)
    assert bool(sig["entry_signal"].iloc[-1])


@pytest.mark.parametrize("name", list(STRATEGY_FACTORIES))
@pytest.mark.parametrize("symbol", PHASE2_SYMBOLS)
def test_phase2_backtest_runs_without_lookahead(name: str, symbol: str) -> None:
    df = _make_symbol_df(symbol)
    res = run_backtest(df, STRATEGY_FACTORIES[name](), BacktestConfig(entry_mode="open"))
    assert isinstance(res, BacktestResult)
    assert len(res.equity_curve) == len(df)
    for _, t in res.trades.iterrows():
        assert pd.Timestamp(t["entry_date"]) > pd.Timestamp(t["signal_date"])
        assert pd.Timestamp(t["exit_date"]) >= pd.Timestamp(t["entry_date"])


def test_rank_by_liquidity() -> None:
    cands = [
        {"symbol": "2308", "avg_turnover_20d": 5e8},
        {"symbol": "2330", "avg_turnover_20d": 5e10},
        {"symbol": "2382", "avg_turnover_20d": float("nan")},
        {"symbol": "2317", "avg_turnover_20d": 2e10},
        {"symbol": "2454", "avg_turnover_20d": None},
    ]
    snapshot = [dict(c) for c in cands]
    ranked = rank_by_liquidity(cands)
    assert [c["symbol"] for c in ranked[:3]] == ["2330", "2317", "2308"]
    assert {c["symbol"] for c in ranked[3:]} == {"2382", "2454"}
    assert cands == snapshot or all(a["symbol"] == b["symbol"] for a, b in zip(cands, snapshot))
    assert [c["symbol"] for c in rank_by_liquidity(cands, top_n=2)] == ["2330", "2317"]
    assert rank_by_liquidity([]) == []

    frame = pd.DataFrame(cands)
    rdf = rank_by_liquidity(frame)
    assert list(rdf["symbol"].iloc[:3]) == ["2330", "2317", "2308"]
    assert len(rank_by_liquidity(frame, top_n=1)) == 1
    assert PullbackStrategy.rank_by_liquidity(cands)[0]["symbol"] == "2330"
    with pytest.raises(ValueError):
        rank_by_liquidity(cands, top_n=-1)
