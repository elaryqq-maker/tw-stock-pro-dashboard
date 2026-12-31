"""Baseline 5MA/20MA crossover strategy for pipeline and no-look-ahead verification."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from strategies.base import BaseStrategy


class SampleMAStrategy(BaseStrategy):
    """Simple causal 5MA / 20MA golden-cross & death-cross baseline strategy."""

    name: str = "SampleMA (5MA/20MA)"
    description: str = (
        "Baseline moving-average crossover strategy: enters on 5MA crossing above 20MA, "
        "exits on 5MA crossing below 20MA, with fixed percentage stop-loss and 2R take-profit."
    )

    def __init__(self, params: Optional[dict[str, Any]] = None) -> None:
        defaults: dict[str, Any] = {
            "stop_loss_pct": 0.05,
            "reward_risk_ratio": 2.0,
        }
        if params:
            defaults.update(params)
        super().__init__(defaults)

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        signals = self.empty_signals(df)
        if df.empty:
            return signals

        stop_loss_pct = float(self.params.get("stop_loss_pct", 0.05))
        rr_ratio = float(self.params.get("reward_risk_ratio", 2.0))
        if not (0.0 < stop_loss_pct < 1.0):
            raise ValueError("stop_loss_pct must be strictly between 0 and 1.")
        if rr_ratio <= 0.0:
            raise ValueError("reward_risk_ratio must be positive.")

        ma5 = df["ma5"].astype(float)
        ma20 = df["ma20"].astype(float)
        close = df["close"].astype(float)

        valid = ma5.notna() & ma20.notna() & ma5.shift(1).notna() & ma20.shift(1).notna()
        golden_cross = valid & (ma5 > ma20) & (ma5.shift(1) <= ma20.shift(1))
        death_cross = valid & (ma5 < ma20) & (ma5.shift(1) >= ma20.shift(1))

        entry_price = np.where(golden_cross, close, np.nan)
        stop_loss = np.where(golden_cross, close * (1.0 - stop_loss_pct), np.nan)
        risk = entry_price - stop_loss
        take_profit_2r = np.where(golden_cross, entry_price + rr_ratio * risk, np.nan)

        signals["entry_signal"] = golden_cross.astype(bool)
        signals["entry_price"] = entry_price.astype(float)
        signals["stop_loss"] = stop_loss.astype(float)
        signals["take_profit_2r"] = take_profit_2r.astype(float)
        signals["exit_signal"] = death_cross.astype(bool)
        return signals
