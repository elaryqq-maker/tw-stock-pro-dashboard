"""Strong Bullish Candle Pullback ("大紅棒強勢回檔") strategy for Taiwan equities."""

from __future__ import annotations

import math
from typing import Any, Optional, overload

import numpy as np
import pandas as pd

from backtest_engine import get_tw_tick_size
from strategies.base import BaseStrategy


@overload
def rank_by_liquidity(
    candidates: pd.DataFrame,
    liquidity_col: str = "avg_turnover_20d",
    top_n: Optional[int] = None,
) -> pd.DataFrame: ...


@overload
def rank_by_liquidity(
    candidates: list[dict[str, Any]],
    liquidity_col: str = "avg_turnover_20d",
    top_n: Optional[int] = None,
) -> list[dict[str, Any]]: ...


def rank_by_liquidity(
    candidates: list[dict[str, Any]] | pd.DataFrame,
    liquidity_col: str = "avg_turnover_20d",
    top_n: Optional[int] = None,
) -> list[dict[str, Any]] | pd.DataFrame:
    """Rank pullback candidates descending by 20-day average turnover (liquidity).

    Supports both ``pd.DataFrame`` and ``list[dict]`` inputs without mutating the caller's object.
    Missing, NaN, or non-numeric liquidity values are placed at the end.
    """
    if top_n is not None and top_n < 0:
        raise ValueError(f"top_n must be non-negative, got {top_n!r}")

    if isinstance(candidates, pd.DataFrame):
        if candidates.empty:
            return candidates.copy()
        if liquidity_col not in candidates.columns:
            raise ValueError(f"Candidates DataFrame missing liquidity column: {liquidity_col!r}")

        sort_key = pd.to_numeric(candidates[liquidity_col], errors="coerce").reset_index(drop=True)
        order = sort_key.sort_values(ascending=False, na_position="last", kind="mergesort").index
        ranked = candidates.iloc[order].copy()
        return ranked.head(top_n) if top_n is not None else ranked

    if isinstance(candidates, list):
        if not candidates:
            return []

        def _sort_key(item: dict[str, Any]) -> tuple[int, float]:
            raw = item.get(liquidity_col) if isinstance(item, dict) else None
            try:
                val = float(raw)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return (1, 0.0)
            if not math.isfinite(val):
                return (1, 0.0)
            return (0, -val)

        ranked_list = sorted(candidates, key=_sort_key)
        return ranked_list[:top_n] if top_n is not None else ranked_list

    raise TypeError(
        f"candidates must be a pandas.DataFrame or list[dict], got {type(candidates).__name__}"
    )


class PullbackStrategy(BaseStrategy):
    """Causal "大紅棒強勢回檔" (Strong Bullish Candle Volume-Contracted Pullback) strategy.

    Setup & Signal Rules (strictly causal, zero look-ahead bias):
    1. Strong bullish candle ("大紅棒") on bar S:
       - Bullish bar (`close > open`) with strong body `(close - open) / open >= min_body_pct`
         or daily return `(close - prev_close) / prev_close >= min_daily_return`,
         closing near the high `(close - low) / (high - low) >= min_close_position`.
       - Volume expansion: `volume >= vol_expansion_ratio * avg_vol_20d`.
       - Uptrend alignment: `close > ma20` and `close > ema20`.
    2. Volume-contracted pullback of 1..5 bars (`min_pullback_bars`..`max_pullback_bars`)
       immediately after bar S:
       - Shrinking volume: `0 < volume < strong_bar_volume * pullback_vol_ratio`.
       - Holds trend support: `close >= ma20`, `close >= ema20`, and `low >= strong_bar_low`.
       - A new strong bullish candle resets the anchor to the new strong bar.
    3. Trigger / Entry signal on valid pullback bar T (executed on bar T+1 by backtest engine):
       - `entry_signal = True`
       - `entry_price = high[T] + get_tw_tick_size(high[T])`
       - `stop_loss = strong_bar_low - get_tw_tick_size(strong_bar_low)` (strictly `< entry_price`)
       - `take_profit_2r = entry_price + reward_risk_ratio * (entry_price - stop_loss)`
    4. Trailing exit signal:
       - `exit_signal = True` when `close < ema20` (pairs with 2R 50% partial TP in backtest engine).
    """

    name: str = "大紅棒強勢回檔 (Pullback)"
    description: str = (
        "Strong bullish volume-expanded candle in an uptrend followed by a 1-5 bar "
        "volume-contracted pullback holding above 20MA/20EMA and the strong candle's low; "
        "triggers at pullback high + 1 tick, stops at strong candle low - 1 tick, "
        "with 2R partial take-profit and 20EMA trailing exit."
    )

    DEFAULT_PARAMS: dict[str, Any] = {
        "min_body_pct": 0.04,
        "min_daily_return": 0.04,
        "min_close_position": 0.65,
        "vol_ma_window": 20,
        "vol_expansion_ratio": 1.5,
        "min_pullback_bars": 1,
        "max_pullback_bars": 5,
        "pullback_vol_ratio": 1.0,
        "reward_risk_ratio": 2.0,
    }

    def __init__(self, params: Optional[dict[str, Any]] = None) -> None:
        merged = dict(self.DEFAULT_PARAMS)
        if params:
            merged.update(params)
        self._validate_params(merged)
        super().__init__(merged)

    @staticmethod
    def _validate_params(params: dict[str, Any]) -> None:
        if float(params["min_body_pct"]) < 0.0:
            raise ValueError("min_body_pct must be non-negative.")
        if float(params["min_daily_return"]) < 0.0:
            raise ValueError("min_daily_return must be non-negative.")
        if not (0.0 <= float(params["min_close_position"]) <= 1.0):
            raise ValueError("min_close_position must be in [0.0, 1.0].")
        if int(params["vol_ma_window"]) < 1:
            raise ValueError("vol_ma_window must be >= 1.")
        if float(params["vol_expansion_ratio"]) <= 0.0:
            raise ValueError("vol_expansion_ratio must be positive.")
        min_pb = int(params["min_pullback_bars"])
        max_pb = int(params["max_pullback_bars"])
        if min_pb < 1 or max_pb < min_pb:
            raise ValueError("Pullback bar bounds must satisfy 1 <= min_pullback_bars <= max_pullback_bars.")
        if float(params["pullback_vol_ratio"]) <= 0.0:
            raise ValueError("pullback_vol_ratio must be positive.")
        if float(params["reward_risk_ratio"]) <= 0.0:
            raise ValueError("reward_risk_ratio must be positive.")

    @staticmethod
    def rank_by_liquidity(
        candidates: list[dict[str, Any]] | pd.DataFrame,
        liquidity_col: str = "avg_turnover_20d",
        top_n: Optional[int] = None,
    ) -> list[dict[str, Any]] | pd.DataFrame:
        """Sort candidate stocks descending by 20-day average turnover."""
        return rank_by_liquidity(candidates, liquidity_col=liquidity_col, top_n=top_n)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute strictly causal pullback signals aligned to ``df.index``."""
        signals = self.empty_signals(df)
        if df.empty:
            return signals

        self._validate_params(self.params)

        min_body_pct = float(self.params["min_body_pct"])
        min_daily_return = float(self.params["min_daily_return"])
        min_close_position = float(self.params["min_close_position"])
        vol_ma_window = int(self.params["vol_ma_window"])
        vol_expansion_ratio = float(self.params["vol_expansion_ratio"])
        min_pullback_bars = int(self.params["min_pullback_bars"])
        max_pullback_bars = int(self.params["max_pullback_bars"])
        pullback_vol_ratio = float(self.params["pullback_vol_ratio"])
        rr_ratio = float(self.params["reward_risk_ratio"])

        opens = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype=float)
        highs = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
        lows = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
        closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
        volumes = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=float)
        ma20s = pd.to_numeric(df["ma20"], errors="coerce").to_numpy(dtype=float)
        ema20s = pd.to_numeric(df["ema20"], errors="coerce").to_numpy(dtype=float)

        # Strictly causal rolling 20-day average volume (uses bars <= T only)
        vol_series = pd.Series(volumes, dtype=float)
        avg_vol_20d = (
            vol_series.rolling(window=vol_ma_window, min_periods=vol_ma_window)
            .mean()
            .to_numpy(dtype=float)
        )

        n = len(df)
        entry_signal = np.zeros(n, dtype=bool)
        entry_price = np.full(n, np.nan, dtype=float)
        stop_loss = np.full(n, np.nan, dtype=float)
        take_profit_2r = np.full(n, np.nan, dtype=float)
        exit_signal = np.zeros(n, dtype=bool)

        setup_active = False
        strong_low = np.nan
        strong_vol = np.nan
        pullback_count = 0

        for i in range(n):
            o = opens[i]
            h = highs[i]
            l = lows[i]
            c = closes[i]
            v = volumes[i]
            ma20 = ma20s[i]
            ema20 = ema20s[i]
            avg_v = avg_vol_20d[i]

            # Exit signal: close < ema20 (only when both are finite)
            if math.isfinite(c) and math.isfinite(ema20) and c < ema20:
                exit_signal[i] = True

            # Validate current bar OHLCV & trend indicators (guard against NaN / halt / zero-vol bars)
            bar_valid = (
                math.isfinite(o)
                and math.isfinite(h)
                and math.isfinite(l)
                and math.isfinite(c)
                and math.isfinite(v)
                and math.isfinite(ma20)
                and math.isfinite(ema20)
                and o > 0.0
                and l > 0.0
                and h >= l
                and c > 0.0
                and v > 0.0
            )
            if not bar_valid:
                setup_active = False
                pullback_count = 0
                continue

            # Check if bar i qualifies as a strong bullish candle ("大紅棒")
            is_strong_bull = False
            if c > o and c > ma20 and c > ema20 and math.isfinite(avg_v) and avg_v > 0.0:
                if v >= vol_expansion_ratio * avg_v:
                    body_pct = (c - o) / o
                    prev_c = closes[i - 1] if i > 0 else np.nan
                    daily_ret = (
                        (c - prev_c) / prev_c
                        if math.isfinite(prev_c) and prev_c > 0.0
                        else -1.0
                    )
                    bar_range = h - l
                    close_pos = (c - l) / bar_range if bar_range > 0.0 else 1.0
                    if (
                        (body_pct >= min_body_pct or daily_ret >= min_daily_return)
                        and close_pos >= min_close_position
                    ):
                        is_strong_bull = True

            if is_strong_bull:
                setup_active = True
                strong_low = l
                strong_vol = v
                pullback_count = 0
                continue

            if not setup_active:
                continue

            # Evaluate whether bar i is a valid volume-contracted pullback bar
            is_valid_pullback = (
                v < strong_vol * pullback_vol_ratio
                and c >= ma20
                and c >= ema20
                and l >= strong_low
            )
            if not is_valid_pullback:
                setup_active = False
                pullback_count = 0
                continue

            pullback_count += 1
            if min_pullback_bars <= pullback_count <= max_pullback_bars:
                ep = round(h + get_tw_tick_size(h), 4)
                sl = round(strong_low - get_tw_tick_size(strong_low), 4)
                if math.isfinite(ep) and math.isfinite(sl) and sl > 0.0 and ep > sl:
                    tp = round(ep + rr_ratio * (ep - sl), 4)
                    if math.isfinite(tp) and tp > ep:
                        entry_signal[i] = True
                        entry_price[i] = ep
                        stop_loss[i] = sl
                        take_profit_2r[i] = tp

            if pullback_count >= max_pullback_bars:
                setup_active = False
                pullback_count = 0

        signals["entry_signal"] = entry_signal
        signals["entry_price"] = entry_price
        signals["stop_loss"] = stop_loss
        signals["take_profit_2r"] = take_profit_2r
        signals["exit_signal"] = exit_signal
        return signals
