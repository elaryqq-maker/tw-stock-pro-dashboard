"""Abstract base class and strict I/O contracts for Taiwan stock trading strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
import pandas as pd

REQUIRED_INPUT_COLUMNS: list[str] = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "foreign_net",
    "trust_net",
    "dealer_net",
    "ma5",
    "ma20",
    "ema20",
    "ma50",
    "ma150",
    "ma200",
    "avg_turnover_20d",
]

REQUIRED_SIGNAL_COLUMNS: list[str] = [
    "entry_signal",
    "entry_price",
    "stop_loss",
    "take_profit_2r",
    "exit_signal",
]


class BaseStrategy(ABC):
    """Abstract base strategy enforcing strict 16-column input and 5-column signal output contracts."""

    name: str = "BaseStrategy"
    description: str = "Abstract trading strategy base class."

    def __init__(self, params: Optional[dict[str, Any]] = None) -> None:
        self.params: dict[str, Any] = dict(params) if params is not None else {}

    def empty_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create a properly typed, index-aligned empty signals DataFrame."""
        return pd.DataFrame(
            {
                "entry_signal": pd.Series(False, index=df.index, dtype=bool),
                "entry_price": pd.Series(np.nan, index=df.index, dtype=float),
                "stop_loss": pd.Series(np.nan, index=df.index, dtype=float),
                "take_profit_2r": pd.Series(np.nan, index=df.index, dtype=float),
                "exit_signal": pd.Series(False, index=df.index, dtype=bool),
            },
            index=df.index,
        )

    def validate_input(self, df: pd.DataFrame) -> None:
        """Validate that input DataFrame conforms to the 16-column standardized contract."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas.DataFrame, got {type(df).__name__}")
        missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Input DataFrame missing required columns: {missing}")
        if not df.empty:
            dates = pd.to_datetime(df["date"], errors="coerce")
            if dates.isna().any():
                raise ValueError("Input DataFrame contains invalid/NaT values in 'date' column.")
            if not dates.is_monotonic_increasing:
                raise ValueError("Input DataFrame must be sorted ascending by 'date'.")

    def validate_output(self, signals: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and normalize strategy signal output to exact columns, dtypes, and index."""
        if not isinstance(signals, pd.DataFrame):
            raise TypeError(f"Expected signals DataFrame, got {type(signals).__name__}")

        missing = [col for col in REQUIRED_SIGNAL_COLUMNS if col not in signals.columns]
        if missing:
            raise ValueError(f"Signals DataFrame missing required columns: {missing}")

        if len(signals) != len(df) or not signals.index.equals(df.index):
            raise ValueError("Signals DataFrame index must align identically with input df.index.")

        out = pd.DataFrame(index=df.index)
        out["entry_signal"] = signals["entry_signal"].fillna(False).astype(bool)
        out["entry_price"] = pd.to_numeric(signals["entry_price"], errors="coerce").astype(float)
        out["stop_loss"] = pd.to_numeric(signals["stop_loss"], errors="coerce").astype(float)
        out["take_profit_2r"] = pd.to_numeric(signals["take_profit_2r"], errors="coerce").astype(float)
        out["exit_signal"] = signals["exit_signal"].fillna(False).astype(bool)

        entries = out["entry_signal"]
        if entries.any():
            ep = out.loc[entries, "entry_price"]
            sl = out.loc[entries, "stop_loss"]
            tp = out.loc[entries, "take_profit_2r"]
            if not (np.isfinite(ep).all() and np.isfinite(sl).all() and np.isfinite(tp).all()):
                raise ValueError("All entry_signal=True rows must have finite entry_price, stop_loss, take_profit_2r.")
            if not (sl < ep).all():
                raise ValueError("All entry_signal=True rows must satisfy stop_loss < entry_price.")
            if not (tp > ep).all():
                raise ValueError("All entry_signal=True rows must satisfy take_profit_2r > entry_price.")

        return out[REQUIRED_SIGNAL_COLUMNS]

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute causal trading signals using only information available at or before each bar."""

    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate input, generate signals, and validate/normalize output."""
        self.validate_input(df)
        signals = self.generate_signals(df)
        return self.validate_output(signals, df)
