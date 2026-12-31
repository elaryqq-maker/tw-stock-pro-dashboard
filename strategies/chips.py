"""Institutional Chips Resonance strategy (三大法人籌碼共振) for Taiwan equities."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from strategies.base import BaseStrategy


class ChipsResonanceStrategy(BaseStrategy):
    """Causal institutional chips resonance strategy (三大法人籌碼共振).

    Entry conditions (evaluated strictly up to bar T, zero look-ahead):
    1. Institutional consecutive buying: foreign investors (外資) net buy > 0
       for `consecutive_days` consecutive bars OR investment trust (投信) net buy > 0
       for `consecutive_days` consecutive bars.
    2. Trend & launch point: `close > ma20`, bullish MA alignment
       (`ma5 > ma20` and (`ma20 >= ma20.shift(1)` or `close > ma50`)), and
       mild volume expansion (`min_vol_ratio <= volume / avg_vol_20d <= max_vol_ratio`).
    3. Risk/reward levels:
       - `entry_price`: bar T close.
       - `stop_loss`: `min(recent N-day low, ema20) * (1 - stop_buffer_pct)`
         (strictly < `entry_price` and > 0).
       - `take_profit_2r`: `entry_price + reward_risk_ratio * (entry_price - stop_loss)`.

    Exit condition:
    - `close < ema20` (trend break) OR both foreign and trust net selling for
      `exit_sell_days` consecutive bars.

    Offline chips degradation:
    - If `df.attrs.get("chips_offline")` is True, or if `foreign_net`, `trust_net`,
      and `dealer_net` are all 0 / NaN across the DataFrame, returns empty signals
      gracefully without raising an exception and marks `self.last_status = "chips_offline"`
      plus `signals.attrs["chips_offline"] = True` and `signals.attrs["status_message"]`.
    """

    name: str = "三大法人籌碼共振"
    description: str = (
        "外資或投信連續買超搭配均線多頭排列與溫和放量之籌碼共振策略，"
        "採近五日低點與 EMA20 設停損、2R 停利，籌碼離線時自動安全降級回傳空訊號。"
    )

    OFFLINE_MESSAGE: str = "籌碼資料暫離線，策略回傳空訊號"

    def __init__(
        self,
        params: Optional[dict[str, Any]] = None,
        *,
        consecutive_days: Optional[int] = None,
        min_vol_ratio: Optional[float] = None,
        max_vol_ratio: Optional[float] = None,
        vol_ma_window: Optional[int] = None,
        stop_lookback: Optional[int] = None,
        stop_buffer_pct: Optional[float] = None,
        fallback_stop_pct: Optional[float] = None,
        reward_risk_ratio: Optional[float] = None,
        exit_sell_days: Optional[int] = None,
    ) -> None:
        defaults: dict[str, Any] = {
            "consecutive_days": 5,
            "min_vol_ratio": 1.1,
            "max_vol_ratio": 3.5,
            "vol_ma_window": 20,
            "stop_lookback": 5,
            "stop_buffer_pct": 0.005,
            "fallback_stop_pct": 0.03,
            "reward_risk_ratio": 2.0,
            "exit_sell_days": 3,
        }
        if params:
            defaults.update(params)

        overrides: dict[str, Any] = {
            "consecutive_days": consecutive_days,
            "min_vol_ratio": min_vol_ratio,
            "max_vol_ratio": max_vol_ratio,
            "vol_ma_window": vol_ma_window,
            "stop_lookback": stop_lookback,
            "stop_buffer_pct": stop_buffer_pct,
            "fallback_stop_pct": fallback_stop_pct,
            "reward_risk_ratio": reward_risk_ratio,
            "exit_sell_days": exit_sell_days,
        }
        for key, value in overrides.items():
            if value is not None:
                defaults[key] = value

        super().__init__(defaults)
        self.last_status: str = "ok"
        self.last_status_message: str = ""
        self._last_attrs: dict[str, Any] = {}

    @staticmethod
    def _to_float_series(df: pd.DataFrame, col: str) -> pd.Series:
        return pd.to_numeric(df[col], errors="coerce").astype(float)

    def _is_chips_offline(
        self,
        df: pd.DataFrame,
        foreign_net: pd.Series,
        trust_net: pd.Series,
        dealer_net: pd.Series,
    ) -> bool:
        if bool(df.attrs.get("chips_offline", False)):
            return True
        f_vals = np.nan_to_num(foreign_net.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        t_vals = np.nan_to_num(trust_net.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        d_vals = np.nan_to_num(dealer_net.to_numpy(dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        return bool(
            np.all(f_vals == 0.0)
            and np.all(t_vals == 0.0)
            and np.all(d_vals == 0.0)
        )

    def _mark_signals_status(
        self,
        signals: pd.DataFrame,
        *,
        status: str,
        chips_offline: bool,
        message: str,
    ) -> pd.DataFrame:
        self.last_status = status
        self.last_status_message = message
        attrs = {
            "status": status,
            "chips_offline": chips_offline,
            "status_message": message,
        }
        self._last_attrs = dict(attrs)
        signals.attrs.update(attrs)
        return signals

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate causal institutional chips resonance signals."""
        signals = self.empty_signals(df)

        if df.empty:
            if bool(df.attrs.get("chips_offline", False)):
                return self._mark_signals_status(
                    signals,
                    status="chips_offline",
                    chips_offline=True,
                    message=self.OFFLINE_MESSAGE,
                )
            return self._mark_signals_status(
                signals,
                status="empty",
                chips_offline=False,
                message="輸入資料為空，策略回傳空訊號",
            )

        consecutive_days = max(1, int(self.params.get("consecutive_days", 5)))
        min_vol_ratio = float(self.params.get("min_vol_ratio", 1.1))
        max_vol_ratio_raw = self.params.get("max_vol_ratio", 3.5)
        max_vol_ratio = (
            float(max_vol_ratio_raw)
            if max_vol_ratio_raw is not None and float(max_vol_ratio_raw) > 0.0
            else None
        )
        vol_ma_window = max(1, int(self.params.get("vol_ma_window", 20)))
        stop_lookback = max(1, int(self.params.get("stop_lookback", 5)))
        stop_buffer_pct = float(self.params.get("stop_buffer_pct", 0.005))
        fallback_stop_pct = float(self.params.get("fallback_stop_pct", 0.03))
        rr_ratio = float(self.params.get("reward_risk_ratio", 2.0))
        exit_sell_days = max(1, int(self.params.get("exit_sell_days", 3)))

        if not (0.0 <= stop_buffer_pct < 0.5):
            raise ValueError("stop_buffer_pct must be in [0.0, 0.5).")
        if not (0.0 < fallback_stop_pct < 0.5):
            raise ValueError("fallback_stop_pct must be in (0.0, 0.5).")
        if rr_ratio <= 0.0:
            raise ValueError("reward_risk_ratio must be positive.")

        foreign_net = self._to_float_series(df, "foreign_net")
        trust_net = self._to_float_series(df, "trust_net")
        dealer_net = self._to_float_series(df, "dealer_net")

        # Graceful degradation when institutional chips data is offline / unavailable
        if self._is_chips_offline(df, foreign_net, trust_net, dealer_net):
            return self._mark_signals_status(
                signals,
                status="chips_offline",
                chips_offline=True,
                message=self.OFFLINE_MESSAGE,
            )

        close = self._to_float_series(df, "close")
        low = self._to_float_series(df, "low")
        volume = self._to_float_series(df, "volume")
        ma5 = self._to_float_series(df, "ma5")
        ma20 = self._to_float_series(df, "ma20")
        ema20 = self._to_float_series(df, "ema20")
        ma50 = self._to_float_series(df, "ma50")

        # 1. Institutional consecutive buying (strictly causal rolling window)
        foreign_pos = (foreign_net > 0.0).fillna(False).astype(int)
        trust_pos = (trust_net > 0.0).fillna(False).astype(int)
        foreign_streak = (
            foreign_pos.rolling(window=consecutive_days, min_periods=consecutive_days).sum()
            == consecutive_days
        )
        trust_streak = (
            trust_pos.rolling(window=consecutive_days, min_periods=consecutive_days).sum()
            == consecutive_days
        )
        inst_resonance = (foreign_streak | trust_streak).fillna(False)

        # 2. Trend & launch point (strictly causal)
        close_above_ma20 = (close > ma20).fillna(False)
        ma5_above_ma20 = (ma5 > ma20).fillna(False)
        ma20_rising = (ma20 >= ma20.shift(1)).fillna(False)
        close_above_ma50 = (close > ma50).fillna(False)
        trend_ok = close_above_ma20 & ma5_above_ma20 & (ma20_rising | close_above_ma50)

        # Mild volume expansion (exclude zero-volume halt bars and optional blow-off spikes)
        avg_vol_20d = volume.rolling(window=vol_ma_window, min_periods=vol_ma_window).mean()
        safe_avg_vol = avg_vol_20d.where(avg_vol_20d > 0.0, np.nan)
        vol_ratio = volume / safe_avg_vol
        vol_ok = (volume > 0.0) & vol_ratio.notna() & np.isfinite(vol_ratio) & (vol_ratio >= min_vol_ratio)
        if max_vol_ratio is not None:
            vol_ok = vol_ok & (vol_ratio <= max_vol_ratio)
        vol_ok = vol_ok.fillna(False)

        # 3. Exit signal: close < ema20 OR both foreign & trust selling consecutively
        ema20_break = (close.notna() & ema20.notna() & (close < ema20)).fillna(False)
        both_inst_sell = ((foreign_net < 0.0) & (trust_net < 0.0)).fillna(False).astype(int)
        inst_sell_streak = (
            both_inst_sell.rolling(window=exit_sell_days, min_periods=exit_sell_days).sum()
            == exit_sell_days
        ).fillna(False)
        exit_signal = (ema20_break | inst_sell_streak).astype(bool)

        # 4. Entry price, stop-loss, and 2R take-profit
        price_valid = (
            close.notna()
            & np.isfinite(close)
            & (close > 0.0)
            & low.notna()
            & np.isfinite(low)
            & (low > 0.0)
            & ma5.notna()
            & ma20.notna()
        )
        raw_entry = price_valid & inst_resonance & trend_ok & vol_ok & (~exit_signal)

        recent_low = low.where(low > 0.0, np.nan).rolling(window=stop_lookback, min_periods=1).min()
        valid_ema20 = ema20.where(ema20.notna() & np.isfinite(ema20) & (ema20 > 0.0), np.nan)
        support_ref = pd.Series(
            np.fmin(recent_low.to_numpy(dtype=float), valid_ema20.to_numpy(dtype=float)),
            index=df.index,
            dtype=float,
        )
        candidate_stop = support_ref * (1.0 - stop_buffer_pct)
        fallback_stop = close * (1.0 - fallback_stop_pct)

        use_candidate = (
            candidate_stop.notna()
            & np.isfinite(candidate_stop)
            & (candidate_stop > 0.0)
            & (candidate_stop < close)
        )
        resolved_stop = candidate_stop.where(use_candidate, fallback_stop)

        valid_levels = (
            np.isfinite(close)
            & np.isfinite(resolved_stop)
            & (resolved_stop > 0.0)
            & (resolved_stop < close)
        )
        entry_signal = (raw_entry & valid_levels).fillna(False).astype(bool)

        entry_price = np.where(entry_signal, close.to_numpy(dtype=float), np.nan)
        stop_loss = np.where(entry_signal, resolved_stop.to_numpy(dtype=float), np.nan)
        take_profit_2r = np.where(
            entry_signal,
            entry_price + rr_ratio * (entry_price - stop_loss),
            np.nan,
        )

        signals["entry_signal"] = entry_signal
        signals["entry_price"] = entry_price.astype(float)
        signals["stop_loss"] = stop_loss.astype(float)
        signals["take_profit_2r"] = take_profit_2r.astype(float)
        signals["exit_signal"] = exit_signal

        return self._mark_signals_status(
            signals,
            status="ok",
            chips_offline=False,
            message="",
        )

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate input, generate signals, validate output, and preserve status attrs."""
        out = super().run(df)
        out.attrs.update(self._last_attrs)
        return out
