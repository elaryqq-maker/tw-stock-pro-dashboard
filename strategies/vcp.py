"""Minervini-style VCP (Volatility Contraction Pattern) trend template & breakout strategy."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from backtest_engine import get_tw_tick_size
from strategies.base import BaseStrategy


class VCPStrategy(BaseStrategy):
    """Causal Minervini-style VCP trend template and volume breakout strategy.

    Entry conditions (strictly causal, using only information available up to bar T):
    1. Trend template:
       - close > ma50, close > ma150, close > ma200
       - Bullish MA alignment: ma50 > ma150 > ma200
       - ma200 is non-decreasing over the recent `ma200_slope_lookback` bars
    2. Volatility contraction (evaluated over bars ending at T-1 so bar T breakout
       is not penalized):
       - Recent `contraction_window`-bar range `(high - low) / ref_close <= max_contraction_range`
       - Contracting relative to prior `prior_vol_window`-bar range:
         `recent_range_pct <= contraction_ratio * prior_range_pct`
    3. Volume breakout:
       - `close > prior_pivot_high` (strictly shifted by 1 bar to exclude bar T)
       - `volume >= volume_mult * avg_volume_20d` (strictly backward-looking)

    Risk & Exit:
    - `entry_price`: bar T close
    - `stop_loss`: consolidation pivot low (capped by `max_stop_loss_pct` and at least
      1 Taiwan tick below `entry_price`, strictly positive)
    - `take_profit_2r`: `entry_price + reward_risk_ratio * (entry_price - stop_loss)`
    - `exit_signal`: `close < ema20` (for T+1 open trailing stop exit)
    """

    name: str = "動能突破 / VCP 趨勢模板"
    description: str = (
        "Minervini-style VCP trend template strategy: requires bullish MA50>MA150>MA200 "
        "alignment with non-decreasing MA200, 10-bar volatility contraction relative to "
        "prior 30-bar range, and volume-backed breakout above the prior pivot high. "
        "Uses pivot-low stop-loss, 2R take-profit, and EMA20 trailing exit."
    )

    def __init__(self, params: Optional[dict[str, Any]] = None) -> None:
        defaults: dict[str, Any] = {
            "ma200_slope_lookback": 20,
            "contraction_window": 10,
            "prior_vol_window": 30,
            "max_contraction_range": 0.12,
            "contraction_ratio": 0.85,
            "pivot_window": 10,
            "volume_ma_window": 20,
            "volume_mult": 1.5,
            "max_stop_loss_pct": 0.12,
            "reward_risk_ratio": 2.0,
        }
        if params:
            defaults.update(params)
        super().__init__(defaults)

    def _validate_params(self) -> dict[str, Any]:
        ma200_slope_lookback = int(self.params.get("ma200_slope_lookback", 20))
        contraction_window = int(self.params.get("contraction_window", 10))
        prior_vol_window = int(self.params.get("prior_vol_window", 30))
        max_contraction_range = float(self.params.get("max_contraction_range", 0.12))
        contraction_ratio = float(self.params.get("contraction_ratio", 0.85))
        pivot_window = int(self.params.get("pivot_window", 10))
        volume_ma_window = int(self.params.get("volume_ma_window", 20))
        volume_mult = float(self.params.get("volume_mult", 1.5))
        max_stop_loss_pct = float(self.params.get("max_stop_loss_pct", 0.12))
        rr_ratio = float(self.params.get("reward_risk_ratio", 2.0))

        if ma200_slope_lookback < 1:
            raise ValueError("ma200_slope_lookback must be >= 1.")
        if contraction_window < 2:
            raise ValueError("contraction_window must be >= 2.")
        if prior_vol_window <= contraction_window:
            raise ValueError("prior_vol_window must be greater than contraction_window.")
        if not (0.0 < max_contraction_range < 1.0):
            raise ValueError("max_contraction_range must be strictly between 0 and 1.")
        if not (0.0 < contraction_ratio <= 1.0):
            raise ValueError("contraction_ratio must be in (0, 1].")
        if pivot_window < 2:
            raise ValueError("pivot_window must be >= 2.")
        if volume_ma_window < 1:
            raise ValueError("volume_ma_window must be >= 1.")
        if volume_mult <= 0.0:
            raise ValueError("volume_mult must be positive.")
        if not (0.0 < max_stop_loss_pct < 1.0):
            raise ValueError("max_stop_loss_pct must be strictly between 0 and 1.")
        if rr_ratio <= 0.0:
            raise ValueError("reward_risk_ratio must be positive.")

        return {
            "ma200_slope_lookback": ma200_slope_lookback,
            "contraction_window": contraction_window,
            "prior_vol_window": prior_vol_window,
            "max_contraction_range": max_contraction_range,
            "contraction_ratio": contraction_ratio,
            "pivot_window": pivot_window,
            "volume_ma_window": volume_ma_window,
            "volume_mult": volume_mult,
            "max_stop_loss_pct": max_stop_loss_pct,
            "reward_risk_ratio": rr_ratio,
        }

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        signals = self.empty_signals(df)
        cfg = self._validate_params()

        if df.empty:
            return signals

        high = pd.to_numeric(df["high"], errors="coerce").astype(float)
        low = pd.to_numeric(df["low"], errors="coerce").astype(float)
        close = pd.to_numeric(df["close"], errors="coerce").astype(float)
        volume = pd.to_numeric(df["volume"], errors="coerce").astype(float)
        ema20 = pd.to_numeric(df["ema20"], errors="coerce").astype(float)
        ma50 = pd.to_numeric(df["ma50"], errors="coerce").astype(float)
        ma150 = pd.to_numeric(df["ma150"], errors="coerce").astype(float)
        ma200 = pd.to_numeric(df["ma200"], errors="coerce").astype(float)

        # Exit signal: close < ema20 (for T+1 open trailing stop exit)
        valid_exit = np.isfinite(close) & np.isfinite(ema20) & (close > 0.0) & (ema20 > 0.0)
        exit_signal = (valid_exit & (close < ema20)).astype(bool)
        signals["exit_signal"] = exit_signal

        # 1. Minervini-style trend template (strictly causal)
        ma200_prev = ma200.shift(cfg["ma200_slope_lookback"])
        valid_trend = (
            np.isfinite(close)
            & np.isfinite(ma50)
            & np.isfinite(ma150)
            & np.isfinite(ma200)
            & np.isfinite(ma200_prev)
            & (close > 0.0)
            & (ma50 > 0.0)
            & (ma150 > 0.0)
            & (ma200 > 0.0)
        )
        trend_ok = (
            valid_trend
            & (close > ma50)
            & (close > ma150)
            & (close > ma200)
            & (ma50 > ma150)
            & (ma150 > ma200)
            & (ma200 >= ma200_prev)
        )

        # 2. Volatility contraction over prior consolidation window (shifted by 1 bar)
        prev_high = high.shift(1)
        prev_low = low.shift(1)
        ref_close = close.shift(1)

        c_win = cfg["contraction_window"]
        p_win = cfg["prior_vol_window"]

        recent_high = prev_high.rolling(window=c_win, min_periods=c_win).max()
        recent_low = prev_low.rolling(window=c_win, min_periods=c_win).min()
        prior_high = prev_high.rolling(window=p_win, min_periods=p_win).max()
        prior_low = prev_low.rolling(window=p_win, min_periods=p_win).min()

        valid_vol = (
            np.isfinite(recent_high)
            & np.isfinite(recent_low)
            & np.isfinite(prior_high)
            & np.isfinite(prior_low)
            & np.isfinite(ref_close)
            & (ref_close > 0.0)
            & (recent_high >= recent_low)
            & (prior_high >= prior_low)
        )

        safe_ref_close = ref_close.where(ref_close > 0.0, np.nan)
        recent_range_pct = (recent_high - recent_low) / safe_ref_close
        prior_range_pct = (prior_high - prior_low) / safe_ref_close

        contraction_ok = (
            valid_vol
            & (prior_range_pct > 0.0)
            & (recent_range_pct <= cfg["max_contraction_range"])
            & (recent_range_pct <= cfg["contraction_ratio"] * prior_range_pct)
        )

        # 3. Volume breakout above prior pivot high (strictly excluding bar T)
        piv_win = cfg["pivot_window"]
        pivot_high = prev_high.rolling(window=piv_win, min_periods=piv_win).max()
        pivot_low = prev_low.rolling(window=piv_win, min_periods=piv_win).min()

        vol_win = cfg["volume_ma_window"]
        avg_vol = volume.shift(1).rolling(window=vol_win, min_periods=vol_win).mean()

        valid_breakout = (
            np.isfinite(pivot_high)
            & np.isfinite(pivot_low)
            & np.isfinite(volume)
            & np.isfinite(avg_vol)
            & (pivot_high > 0.0)
            & (pivot_low > 0.0)
            & (volume > 0.0)
            & (avg_vol > 0.0)
        )
        breakout_ok = (
            valid_breakout
            & (close > pivot_high)
            & (volume >= cfg["volume_mult"] * avg_vol)
        )

        raw_entry = trend_ok & contraction_ok & breakout_ok
        if not raw_entry.any():
            return signals

        # 4. Compute entry_price, stop_loss, take_profit_2r on entry bars
        entry_signal_arr = raw_entry.to_numpy(dtype=bool, copy=True)
        entry_price_arr = np.full(len(df), np.nan, dtype=float)
        stop_loss_arr = np.full(len(df), np.nan, dtype=float)
        tp_2r_arr = np.full(len(df), np.nan, dtype=float)

        close_vals = close.to_numpy(dtype=float)
        pivot_low_vals = pivot_low.to_numpy(dtype=float)
        max_sl_pct = cfg["max_stop_loss_pct"]
        rr_ratio = cfg["reward_risk_ratio"]

        for idx in np.flatnonzero(entry_signal_arr):
            ep = float(close_vals[idx])
            if not np.isfinite(ep) or ep <= 0.0:
                entry_signal_arr[idx] = False
                continue

            tick = get_tw_tick_size(ep)
            sl_floor = ep * (1.0 - max_sl_pct)
            raw_sl = float(pivot_low_vals[idx])
            if not np.isfinite(raw_sl) or raw_sl <= 0.0:
                raw_sl = sl_floor
            sl = max(raw_sl, sl_floor)

            # Enforce stop_loss strictly below entry_price by at least 1 TW tick
            if sl > ep - tick:
                sl = ep - tick

            if not np.isfinite(sl) or sl <= 0.0 or sl >= ep:
                entry_signal_arr[idx] = False
                continue

            tp = ep + rr_ratio * (ep - sl)
            if not np.isfinite(tp) or tp <= ep:
                entry_signal_arr[idx] = False
                continue

            entry_price_arr[idx] = ep
            stop_loss_arr[idx] = sl
            tp_2r_arr[idx] = tp

        signals["entry_signal"] = pd.Series(entry_signal_arr, index=df.index, dtype=bool)
        signals["entry_price"] = pd.Series(entry_price_arr, index=df.index, dtype=float)
        signals["stop_loss"] = pd.Series(stop_loss_arr, index=df.index, dtype=float)
        signals["take_profit_2r"] = pd.Series(tp_2r_arr, index=df.index, dtype=float)
        return signals
