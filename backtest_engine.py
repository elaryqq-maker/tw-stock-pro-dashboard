"""Strict no-look-ahead backtest engine and position sizing for Taiwan equities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from strategies.base import BaseStrategy

TRADE_COLUMNS: list[str] = [
    "signal_date",
    "entry_date",
    "exit_date",
    "entry_price",
    "exit_price",
    "stop_loss",
    "take_profit_2r",
    "shares",
    "partial_tp_taken",
    "gross_pnl",
    "fees",
    "net_pnl",
    "return_pct",
    "r_multiple",
    "exit_reason",
]


def get_tw_tick_size(price: float) -> float:
    """Return standard Taiwan Stock Exchange (TWSE/TPEx) price tick size."""
    p = float(price)
    if not math.isfinite(p) or p <= 0.0:
        raise ValueError(f"price must be a positive finite number, got {price!r}")
    if p < 10.0:
        return 0.01
    if p < 50.0:
        return 0.05
    if p < 100.0:
        return 0.1
    if p < 500.0:
        return 0.5
    if p < 1000.0:
        return 1.0
    return 5.0


@dataclass
class BacktestConfig:
    """Configuration for Taiwan stock backtest execution and risk management."""

    initial_capital: float = 1_000_000.0
    commission_rate: float = 0.001425
    commission_discount: float = 0.6
    tax_rate: float = 0.003
    risk_per_trade: float = 0.01
    partial_tp_ratio: float = 0.5
    use_ema20_trailing: bool = True
    entry_mode: str = "open"  # "open" or "trigger"

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive.")
        if self.entry_mode not in ("open", "trigger"):
            raise ValueError(f"entry_mode must be 'open' or 'trigger', got {self.entry_mode!r}")
        if not (0.0 <= self.partial_tp_ratio <= 1.0):
            raise ValueError("partial_tp_ratio must be in [0.0, 1.0].")
        if self.risk_per_trade <= 0.0:
            raise ValueError("risk_per_trade must be positive.")


@dataclass
class BacktestMetrics:
    """Summary performance metrics for a backtest run."""

    win_rate: float
    profit_factor: float
    avg_win_loss_ratio: float
    expectancy_r: float
    max_drawdown: float
    cagr: float
    total_return: float
    total_trades: int


@dataclass
class BacktestResult:
    """Complete output of a backtest run."""

    metrics: BacktestMetrics
    trades: pd.DataFrame
    equity_curve: pd.DataFrame
    signals: pd.DataFrame
    config: BacktestConfig

    @property
    def win_rate(self) -> float:
        return self.metrics.win_rate

    @property
    def profit_factor(self) -> float:
        return self.metrics.profit_factor

    @property
    def avg_win_loss_ratio(self) -> float:
        return self.metrics.avg_win_loss_ratio

    @property
    def expectancy_r(self) -> float:
        return self.metrics.expectancy_r

    @property
    def max_drawdown(self) -> float:
        return self.metrics.max_drawdown

    @property
    def cagr(self) -> float:
        return self.metrics.cagr

    @property
    def total_return(self) -> float:
        return self.metrics.total_return

    @property
    def total_trades(self) -> int:
        return self.metrics.total_trades


def calculate_position_size(
    capital: float,
    risk_pct: float,
    entry_price: float,
    stop_loss: float,
) -> dict[str, Any]:
    """Calculate Taiwan stock position sizing (lots + odd shares) under fixed-fractional risk.

    Returns a dict with keys:
        shares, lots, odd_shares, position_value, risk_amount, risk_per_share, max_risk_budget
    """
    cap = float(capital)
    rpct = float(risk_pct)
    ep = float(entry_price)
    sl = float(stop_loss)

    if cap <= 0.0:
        raise ValueError("capital must be positive.")
    if rpct <= 0.0:
        raise ValueError("risk_pct must be positive.")
    if ep <= 0.0 or sl <= 0.0:
        raise ValueError("entry_price and stop_loss must be positive.")
    if ep <= sl:
        raise ValueError("entry_price must be strictly greater than stop_loss.")

    max_risk_budget = cap * rpct
    risk_per_share = ep - sl
    shares_by_risk = int(math.floor(max_risk_budget / risk_per_share))
    shares_by_capital = int(math.floor(cap / ep))
    shares = max(0, min(shares_by_risk, shares_by_capital))

    lots = shares // 1000
    odd_shares = shares % 1000
    position_value = float(shares * ep)
    risk_amount = float(shares * risk_per_share)

    return {
        "shares": shares,
        "lots": lots,
        "odd_shares": odd_shares,
        "position_value": position_value,
        "risk_amount": risk_amount,
        "risk_per_share": risk_per_share,
        "max_risk_budget": max_risk_budget,
    }


def _buy_fee(notional: float, cfg: BacktestConfig) -> float:
    return notional * cfg.commission_rate * cfg.commission_discount


def _sell_fee_and_tax(notional: float, cfg: BacktestConfig) -> float:
    commission = notional * cfg.commission_rate * cfg.commission_discount
    tax = notional * cfg.tax_rate
    return commission + tax


def _compute_metrics(
    trades_df: pd.DataFrame,
    equity_df: pd.DataFrame,
    initial_capital: float,
) -> BacktestMetrics:
    total_trades = int(len(trades_df))
    if total_trades > 0:
        net_pnls = trades_df["net_pnl"].astype(float)
        r_mults = trades_df["r_multiple"].astype(float)
        wins = net_pnls[net_pnls > 0]
        losses = net_pnls[net_pnls < 0]

        win_rate = float(len(wins) / total_trades)
        gross_profit = float(wins.sum()) if len(wins) > 0 else 0.0
        gross_loss = float(abs(losses.sum())) if len(losses) > 0 else 0.0
        if gross_loss > 0.0:
            profit_factor = float(gross_profit / gross_loss)
        elif gross_profit > 0.0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(abs(losses.mean())) if len(losses) > 0 else 0.0
        if avg_loss > 0.0:
            avg_win_loss_ratio = float(avg_win / avg_loss)
        elif avg_win > 0.0:
            avg_win_loss_ratio = float("inf")
        else:
            avg_win_loss_ratio = 0.0

        expectancy_r = float(r_mults.mean()) if len(r_mults) > 0 else 0.0
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_win_loss_ratio = 0.0
        expectancy_r = 0.0

    if not equity_df.empty:
        final_equity = float(equity_df["equity"].iloc[-1])
        total_return = float((final_equity / initial_capital) - 1.0)
        max_drawdown = float(abs(equity_df["drawdown"].min()))
        start_dt = pd.Timestamp(equity_df["date"].iloc[0])
        end_dt = pd.Timestamp(equity_df["date"].iloc[-1])
        days = max((end_dt - start_dt).days, 0)
        if days > 0 and final_equity > 0.0:
            years = days / 365.25
            cagr = float((final_equity / initial_capital) ** (1.0 / years) - 1.0)
        else:
            cagr = 0.0
    else:
        total_return = 0.0
        max_drawdown = 0.0
        cagr = 0.0

    return BacktestMetrics(
        win_rate=win_rate,
        profit_factor=profit_factor,
        avg_win_loss_ratio=avg_win_loss_ratio,
        expectancy_r=expectancy_r,
        max_drawdown=max_drawdown,
        cagr=cagr,
        total_return=total_return,
        total_trades=total_trades,
    )


def run_backtest(
    df: pd.DataFrame,
    strategy: BaseStrategy,
    config: Optional[BacktestConfig] = None,
) -> BacktestResult:
    """Run a strict no-look-ahead backtest for a single stock and strategy.

    Execution rules:
    - Signals generated on bar T can ONLY execute on bar T+1 (never on bar T).
    - Entry on T+1 open (entry_mode='open') or T+1 intraday trigger with gap handling (entry_mode='trigger').
    - Stop-loss checked intraday (gap down fills at open; otherwise fills at stop_loss).
    - Partial 2R take-profit checked intraday (gap up fills at open; otherwise fills at take_profit_2r).
    - Trailing exit (close < ema20 on bar T) or strategy exit_signal on bar T executes on bar T+1 open.
    - Taiwan transaction costs: buy fee = 0.1425% * discount; sell fee = 0.1425% * discount + 0.3% tax.
    """
    cfg = config if config is not None else BacktestConfig()
    signals = strategy.run(df)

    cash = float(cfg.initial_capital)
    position: Optional[dict[str, Any]] = None
    pending_entry: Optional[dict[str, Any]] = None
    pending_exit_reason: Optional[str] = None

    trades: list[dict[str, Any]] = []
    equity_rows: list[dict[str, Any]] = []
    peak_equity = cash

    dates = pd.to_datetime(df["date"]).reset_index(drop=True)
    opens = df["open"].astype(float).to_numpy()
    highs = df["high"].astype(float).to_numpy()
    lows = df["low"].astype(float).to_numpy()
    closes = df["close"].astype(float).to_numpy()
    ema20s = df["ema20"].astype(float).to_numpy()

    entry_sigs = signals["entry_signal"].to_numpy(dtype=bool)
    sig_entry_prices = signals["entry_price"].to_numpy(dtype=float)
    sig_stop_losses = signals["stop_loss"].to_numpy(dtype=float)
    sig_tp_2rs = signals["take_profit_2r"].to_numpy(dtype=float)
    exit_sigs = signals["exit_signal"].to_numpy(dtype=bool)

    def _close_position(exit_date: pd.Timestamp, exit_price: float, reason: str) -> None:
        nonlocal cash, position
        assert position is not None
        rem_shares = position["remaining_shares"]
        notional = rem_shares * exit_price
        fee = _sell_fee_and_tax(notional, cfg)
        cash += notional - fee

        gross_pnl = position["realized_gross_pnl"] + (exit_price - position["entry_price"]) * rem_shares
        total_fees = position["total_fees"] + fee
        net_pnl = gross_pnl - total_fees

        total_shares = position["initial_shares"]
        weighted_exit_notional = position["partial_exit_notional"] + notional
        avg_exit_price = weighted_exit_notional / total_shares if total_shares > 0 else exit_price

        entry_notional = position["entry_price"] * total_shares
        return_pct = net_pnl / entry_notional if entry_notional > 0 else 0.0
        initial_risk = position["initial_risk_amount"]
        r_multiple = net_pnl / initial_risk if initial_risk > 0 else 0.0

        trades.append(
            {
                "signal_date": position["signal_date"],
                "entry_date": position["entry_date"],
                "exit_date": exit_date,
                "entry_price": float(position["entry_price"]),
                "exit_price": float(avg_exit_price),
                "stop_loss": float(position["stop_loss"]),
                "take_profit_2r": float(position["take_profit_2r"]),
                "shares": int(total_shares),
                "partial_tp_taken": bool(position["partial_tp_taken"]),
                "gross_pnl": float(gross_pnl),
                "fees": float(total_fees),
                "net_pnl": float(net_pnl),
                "return_pct": float(return_pct),
                "r_multiple": float(r_multiple),
                "exit_reason": reason,
            }
        )
        position = None

    n = len(df)
    for i in range(n):
        bar_date = pd.Timestamp(dates.iloc[i])
        bar_open = float(opens[i])
        bar_high = float(highs[i])
        bar_low = float(lows[i])
        bar_close = float(closes[i])
        bar_ema20 = float(ema20s[i])

        # 1. Execute pending exit from bar i-1 at bar i open
        if position is not None and pending_exit_reason is not None:
            _close_position(bar_date, bar_open, pending_exit_reason)
            pending_exit_reason = None

        # 2. Execute pending entry from bar i-1 on bar i (only if flat)
        if position is None and pending_entry is not None:
            fill_price: Optional[float] = None
            sl = float(pending_entry["stop_loss"])
            tp = float(pending_entry["take_profit_2r"])

            if cfg.entry_mode == "open":
                fill_price = bar_open
            else:
                trigger = float(pending_entry["trigger_price"])
                if bar_open >= trigger:
                    fill_price = bar_open
                elif bar_low <= trigger <= bar_high:
                    fill_price = trigger

            if fill_price is not None and fill_price > sl and cash > 0.0:
                buy_fee_rate = cfg.commission_rate * cfg.commission_discount
                sizing = calculate_position_size(
                    capital=cash,
                    risk_pct=cfg.risk_per_trade,
                    entry_price=fill_price,
                    stop_loss=sl,
                )
                shares = sizing["shares"]
                # Ensure total cost including buy commission does not exceed available cash
                max_affordable = int(math.floor(cash / (fill_price * (1.0 + buy_fee_rate))))
                shares = min(shares, max_affordable)

                if shares > 0:
                    entry_notional = shares * fill_price
                    b_fee = _buy_fee(entry_notional, cfg)
                    cash -= entry_notional + b_fee

                    # Keep take_profit_2r aligned with strategy's 2R or recalculate if gap shifted above tp
                    effective_tp = tp if tp > fill_price else fill_price + 2.0 * (fill_price - sl)
                    position = {
                        "signal_date": pending_entry["signal_date"],
                        "entry_date": bar_date,
                        "entry_price": fill_price,
                        "stop_loss": sl,
                        "take_profit_2r": effective_tp,
                        "initial_shares": shares,
                        "remaining_shares": shares,
                        "initial_risk_amount": shares * (fill_price - sl),
                        "partial_tp_taken": False,
                        "partial_exit_notional": 0.0,
                        "realized_gross_pnl": 0.0,
                        "total_fees": b_fee,
                    }
            # Pending entry order expires after bar T+1 regardless of fill
            pending_entry = None

        # 3. Intraday stop-loss and 2R partial take-profit management
        if position is not None:
            sl = position["stop_loss"]
            tp = position["take_profit_2r"]

            # Conservative priority: check stop-loss before take-profit on the same bar
            if bar_open <= sl:
                _close_position(bar_date, bar_open, "stop_loss_gap")
            elif bar_low <= sl:
                _close_position(bar_date, sl, "stop_loss")
            elif (
                not position["partial_tp_taken"]
                and cfg.partial_tp_ratio > 0.0
                and bar_high >= tp
            ):
                tp_fill = bar_open if bar_open >= tp else tp
                rem = position["remaining_shares"]
                tp_shares = rem if cfg.partial_tp_ratio >= 1.0 else int(math.floor(rem * cfg.partial_tp_ratio))
                if tp_shares >= rem and rem > 0:
                    position["partial_tp_taken"] = True
                    _close_position(bar_date, tp_fill, "take_profit_2r")
                elif tp_shares > 0:
                    tp_notional = tp_shares * tp_fill
                    tp_fee = _sell_fee_and_tax(tp_notional, cfg)
                    cash += tp_notional - tp_fee
                    position["remaining_shares"] -= tp_shares
                    position["partial_tp_taken"] = True
                    position["partial_exit_notional"] += tp_notional
                    position["realized_gross_pnl"] += (tp_fill - position["entry_price"]) * tp_shares
                    position["total_fees"] += tp_fee

        # 4. End-of-bar signal evaluation for NEXT bar (T+1)
        pending_exit_reason = None
        if position is not None:
            if exit_sigs[i]:
                pending_exit_reason = "exit_signal"
            elif cfg.use_ema20_trailing and math.isfinite(bar_ema20) and bar_close < bar_ema20:
                pending_exit_reason = "ema20_trailing"
        else:
            if entry_sigs[i]:
                pending_entry = {
                    "signal_date": bar_date,
                    "trigger_price": float(sig_entry_prices[i]),
                    "stop_loss": float(sig_stop_losses[i]),
                    "take_profit_2r": float(sig_tp_2rs[i]),
                }

        # 5. Mark-to-market equity snapshot
        pos_value = float(position["remaining_shares"] * bar_close) if position is not None else 0.0
        equity = float(cash + pos_value)
        if equity > peak_equity:
            peak_equity = equity
        drawdown = float((equity / peak_equity) - 1.0) if peak_equity > 0.0 else 0.0

        equity_rows.append(
            {
                "date": bar_date,
                "equity": equity,
                "cash": float(cash),
                "position_value": pos_value,
                "drawdown": drawdown,
            }
        )

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else pd.DataFrame(columns=TRADE_COLUMNS)
    equity_df = (
        pd.DataFrame(equity_rows)
        if equity_rows
        else pd.DataFrame(columns=["date", "equity", "cash", "position_value", "drawdown"])
    )
    metrics = _compute_metrics(trades_df, equity_df, cfg.initial_capital)

    return BacktestResult(
        metrics=metrics,
        trades=trades_df,
        equity_curve=equity_df,
        signals=signals,
        config=cfg,
    )
