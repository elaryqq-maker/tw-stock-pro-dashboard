"""Mobile-First RWD Streamlit Dashboard for Taiwan Stock Pro-Trader Quant Scanner."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from backtest_engine import (
    BacktestConfig,
    BacktestResult,
    calculate_position_size,
    run_backtest,
)
from data_loader import DEFAULT_STOCK_POOL, get_stock_pool, load_stock_data
from strategies.base import BaseStrategy
from strategies.chips import ChipsResonanceStrategy
from strategies.pullback import PullbackStrategy
from strategies.vcp import VCPStrategy

# ---------------------------------------------------------------------------
# Page Config & Constants
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="台股職業交易員量化雷達",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

DEFAULT_FAST_SYMBOLS: list[str] = ["2330", "2317", "2454", "2382", "2308"]

STRATEGY_REGISTRY: list[tuple[str, str, type[BaseStrategy]]] = [
    ("vcp", "VCP 波動收縮突破", VCPStrategy),
    ("pullback", "強勢回檔低接", PullbackStrategy),
    ("chips", "法人籌碼共振", ChipsResonanceStrategy),
]


# ---------------------------------------------------------------------------
# Custom Mobile-First Pro-Trader Dark Theme CSS
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
:root {
    --bg-primary: #0B0F19;
    --bg-card: #131A2A;
    --bg-card-elevated: #192236;
    --border-subtle: #243047;
    --text-primary: #F8FAFC;
    --text-secondary: #94A3B8;
    --accent-cyan: #38BDF8;
    --accent-amber: #F59E0B;
    --accent-purple: #A855F7;
    --tw-up: #EF4444;
    --tw-down: #10B981;
}

.stApp {
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

.block-container {
    padding-top: 1.1rem;
    padding-bottom: 2.5rem;
    padding-left: 1rem;
    padding-right: 1rem;
    max-width: 1180px;
}

.hero-header {
    background: linear-gradient(135deg, #131A2A 0%, #1B263F 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    margin-bottom: 1rem;
}

.hero-title {
    font-size: 1.35rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    margin: 0;
    color: var(--text-primary);
}

.hero-subtitle {
    font-size: 0.85rem;
    color: var(--text-secondary);
    margin: 0.3rem 0 0 0;
}

.section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 1.25rem 0 0.7rem 0;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid var(--border-subtle);
}

.section-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 0;
}

.section-badge {
    font-size: 0.74rem;
    font-weight: 600;
    color: var(--accent-cyan);
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.3);
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
}

.offline-banner {
    background: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.45);
    border-left: 4px solid var(--accent-amber);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    margin: 0.6rem 0 1rem 0;
    color: #FDE68A;
    font-size: 0.9rem;
    font-weight: 600;
}

.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 1rem 1.05rem;
    margin-bottom: 0.85rem;
    box-shadow: 0 4px 14px rgba(0, 0, 0, 0.28);
}

.kpi-card-top {
    border-color: rgba(56, 189, 248, 0.55);
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.2), 0 6px 18px rgba(0, 0, 0, 0.35);
}

.kpi-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    margin-bottom: 0.75rem;
    flex-wrap: wrap;
}

.kpi-title-group {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    flex-wrap: wrap;
}

.rank-pill {
    font-size: 0.75rem;
    font-weight: 800;
    padding: 0.2rem 0.55rem;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.18);
    color: var(--accent-cyan);
    border: 1px solid rgba(56, 189, 248, 0.4);
}

.rank-pill-1 {
    background: rgba(245, 158, 11, 0.2);
    color: #FCD34D;
    border-color: rgba(245, 158, 11, 0.5);
}

.strategy-name {
    font-size: 1.02rem;
    font-weight: 700;
    color: var(--text-primary);
}

.degraded-pill {
    font-size: 0.7rem;
    font-weight: 700;
    padding: 0.14rem 0.48rem;
    border-radius: 999px;
    background: rgba(245, 158, 11, 0.16);
    color: #FCD34D;
    border: 1px solid rgba(245, 158, 11, 0.4);
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.65rem;
}

.kpi-metric {
    background: var(--bg-card-elevated);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 10px;
    padding: 0.6rem 0.7rem;
}

.kpi-label {
    font-size: 0.72rem;
    color: var(--text-secondary);
    margin-bottom: 0.2rem;
}

.kpi-value {
    font-size: 1.15rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
    line-height: 1.25;
}

.val-pos { color: #F87171; }
.val-neg { color: #34D399; }
.val-cyan { color: #38BDF8; }
.val-amber { color: #FBBF24; }

.radar-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.65rem;
}

.radar-card-active {
    border-color: rgba(239, 68, 68, 0.55);
    background: linear-gradient(180deg, rgba(239, 68, 68, 0.06) 0%, var(--bg-card) 45%);
}

.radar-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.5rem;
    flex-wrap: wrap;
    margin-bottom: 0.55rem;
}

.stock-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: var(--text-primary);
}

.futures-badge {
    font-size: 0.7rem;
    font-weight: 700;
    padding: 0.14rem 0.45rem;
    border-radius: 6px;
    background: rgba(168, 85, 247, 0.18);
    color: #D8B4FE;
    border: 1px solid rgba(168, 85, 247, 0.4);
    margin-left: 0.35rem;
}

.strat-tag {
    font-size: 0.74rem;
    font-weight: 700;
    padding: 0.18rem 0.55rem;
    border-radius: 999px;
    background: rgba(239, 68, 68, 0.16);
    color: #FCA5A5;
    border: 1px solid rgba(239, 68, 68, 0.4);
}

.radar-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.55rem;
}

.sizer-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 0.75rem;
}

.sizer-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 0.95rem 1rem;
}

.sizer-card-highlight {
    border-color: rgba(56, 189, 248, 0.5);
    background: linear-gradient(135deg, #131A2A 0%, #15253B 100%);
}

.sizer-big {
    font-size: 1.45rem;
    font-weight: 800;
    font-variant-numeric: tabular-nums;
    color: var(--text-primary);
    margin-top: 0.2rem;
}

.sizer-sub {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin-top: 0.2rem;
    font-variant-numeric: tabular-nums;
}

.stButton > button {
    min-height: 44px;
    border-radius: 10px;
    font-weight: 700;
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 0.65rem;
        padding-right: 0.65rem;
    }
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .radar-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .sizer-grid {
        grid-template-columns: 1fr;
    }
    .kpi-value {
        font-size: 1.05rem;
    }
    .sizer-big {
        font-size: 1.3rem;
    }
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Data Loading & Helper Utilities
# ---------------------------------------------------------------------------


@st.cache_data(ttl=3600, show_spinner=False)
def cached_load_stock_data(
    symbol: str,
    period: str = "2y",
    force_chips_offline: bool = False,
) -> tuple[pd.DataFrame, bool]:
    """Load stock OHLCV + chips with Streamlit 1h cache and explicit offline flag."""
    df = load_stock_data(
        symbol=symbol,
        period=period,
        use_cache=True,
        cache_ttl_seconds=3600,
        force_chips_offline=force_chips_offline,
    )
    chips_offline = bool(df.attrs.get("chips_offline", False))
    return df, chips_offline


def load_with_attrs(
    symbol: str,
    period: str,
    force_chips_offline: bool,
) -> pd.DataFrame:
    """Return a DataFrame copy with df.attrs['chips_offline'] guaranteed intact."""
    df, chips_offline = cached_load_stock_data(
        symbol=symbol,
        period=period,
        force_chips_offline=force_chips_offline,
    )
    out = df.copy()
    out.attrs["chips_offline"] = chips_offline
    return out


def format_ratio(val: float) -> str:
    if not math.isfinite(val):
        return "∞" if val > 0 else "0.00"
    return f"{val:.2f}"


def format_pct(val: float, signed: bool = True) -> str:
    if not math.isfinite(val):
        return "N/A"
    pct = val * 100.0
    return f"{pct:+.2f}%" if signed else f"{pct:.2f}%"


def format_r(val: float) -> str:
    if not math.isfinite(val):
        return "N/A"
    return f"{val:+.2f}R"


def format_turnover_twd(val: float) -> str:
    if not math.isfinite(val) or val <= 0:
        return "0.0 億"
    if val >= 1e8:
        return f"{val / 1e8:,.2f} 億"
    return f"{val / 1e4:,.0f} 萬"


def format_price(val: float) -> str:
    if val is None or not math.isfinite(val):
        return "--"
    if val >= 1000:
        return f"{val:,.0f}"
    if val >= 100:
        return f"{val:,.1f}"
    return f"{val:,.2f}"


def value_color_class(val: float, invert: bool = False) -> str:
    if not math.isfinite(val) or val == 0:
        return ""
    is_good = val < 0 if invert else val > 0
    return "val-pos" if is_good else "val-neg"


def build_strategies(enabled_keys: list[str]) -> list[tuple[str, str, BaseStrategy]]:
    instances: list[tuple[str, str, BaseStrategy]] = []
    for key, label, cls in STRATEGY_REGISTRY:
        if key in enabled_keys:
            instances.append((key, label, cls()))
    return instances


def aggregate_strategy_metrics(results: list[BacktestResult]) -> dict[str, Any]:
    """Aggregate BacktestResult metrics across one or more symbols."""
    if not results:
        return {
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "avg_win_loss_ratio": 0.0,
            "expectancy_r": 0.0,
            "max_drawdown": 0.0,
            "total_return": 0.0,
            "total_trades": 0,
        }

    if len(results) == 1:
        m = results[0].metrics
        return {
            "win_rate": m.win_rate,
            "profit_factor": m.profit_factor,
            "avg_win_loss_ratio": m.avg_win_loss_ratio,
            "expectancy_r": m.expectancy_r,
            "max_drawdown": m.max_drawdown,
            "total_return": m.total_return,
            "total_trades": m.total_trades,
        }

    non_empty_trades = [r.trades for r in results if not r.trades.empty]
    if non_empty_trades:
        all_trades = pd.concat(non_empty_trades, ignore_index=True)
        total_trades = int(len(all_trades))
        net_pnls = all_trades["net_pnl"].astype(float)
        r_mults = all_trades["r_multiple"].astype(float)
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
        total_trades = 0
        win_rate = 0.0
        profit_factor = 0.0
        avg_win_loss_ratio = 0.0
        expectancy_r = 0.0

    total_return = float(np.mean([r.total_return for r in results]))
    max_drawdown = float(np.max([r.max_drawdown for r in results]))

    return {
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "avg_win_loss_ratio": avg_win_loss_ratio,
        "expectancy_r": expectancy_r,
        "max_drawdown": max_drawdown,
        "total_return": total_return,
        "total_trades": total_trades,
    }


def extract_latest_signal(df: pd.DataFrame, signals: pd.DataFrame) -> Optional[dict[str, Any]]:
    """Return details of the most recent entry_signal=True row, or None."""
    entries = signals[signals["entry_signal"]]
    if entries.empty:
        return None
    idx = entries.index[-1]
    sig_date = pd.Timestamp(df.loc[idx, "date"])
    last_date = pd.Timestamp(df["date"].iloc[-1])
    bars_ago = int(df.index.get_loc(df.index[-1]) - df.index.get_loc(idx))
    return {
        "idx": idx,
        "signal_date": sig_date,
        "is_today": bool(sig_date == last_date),
        "bars_ago": bars_ago,
        "entry_price": float(signals.loc[idx, "entry_price"]),
        "stop_loss": float(signals.loc[idx, "stop_loss"]),
        "take_profit_2r": float(signals.loc[idx, "take_profit_2r"]),
    }


def build_candlestick_figure(
    df: pd.DataFrame,
    signals: pd.DataFrame,
    symbol: str,
    stock_name: str,
    strategy_label: str,
    lookback_bars: int,
) -> go.Figure:
    """Create mobile-optimized Plotly candlestick chart with dynamic holiday rangebreaks."""
    if lookback_bars > 0 and len(df) > lookback_bars:
        plot_df = df.iloc[-lookback_bars:].copy()
        plot_sig = signals.iloc[-lookback_bars:].copy()
    else:
        plot_df = df.copy()
        plot_sig = signals.copy()

    plot_df["date"] = pd.to_datetime(plot_df["date"]).dt.normalize()

    # Derive every non-trading calendar date (weekends + Taiwan holidays) dynamically
    all_dates = pd.date_range(start=plot_df["date"].min(), end=plot_df["date"].max(), freq="D")
    trading_dates = pd.DatetimeIndex(plot_df["date"].unique())
    missing_dates = all_dates.difference(trading_dates)
    missing_date_strs = [d.strftime("%Y-%m-%d") for d in missing_dates]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.77, 0.23],
    )

    # 1. Candlesticks (Taiwan convention: red up, green down)
    fig.add_trace(
        go.Candlestick(
            x=plot_df["date"],
            open=plot_df["open"],
            high=plot_df["high"],
            low=plot_df["low"],
            close=plot_df["close"],
            name="日K",
            increasing_line_color="#EF4444",
            increasing_fillcolor="#EF4444",
            decreasing_line_color="#10B981",
            decreasing_fillcolor="#10B981",
        ),
        row=1,
        col=1,
    )

    # 2. Moving Averages: 5MA, 20MA, 20EMA
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=plot_df["ma5"],
            mode="lines",
            name="5MA",
            line=dict(color="#F59E0B", width=1.4),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=plot_df["ma20"],
            mode="lines",
            name="20MA",
            line=dict(color="#38BDF8", width=1.6),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["date"],
            y=plot_df["ema20"],
            mode="lines",
            name="20EMA",
            line=dict(color="#A855F7", width=1.6, dash="dot"),
        ),
        row=1,
        col=1,
    )

    # 3. Entry & Exit Signal Markers
    entry_mask = plot_sig["entry_signal"].fillna(False).astype(bool)
    if entry_mask.any():
        entry_rows = plot_df.loc[entry_mask]
        entry_sigs = plot_sig.loc[entry_mask]
        hover_texts = [
            (
                f"<b>進場訊號</b><br>"
                f"日期: {pd.Timestamp(dt).strftime('%Y-%m-%d')}<br>"
                f"進場價: {format_price(ep)}<br>"
                f"停損價: {format_price(sl)}<br>"
                f"2R目標: {format_price(tp)}"
            )
            for dt, ep, sl, tp in zip(
                entry_rows["date"],
                entry_sigs["entry_price"],
                entry_sigs["stop_loss"],
                entry_sigs["take_profit_2r"],
            )
        ]
        fig.add_trace(
            go.Scatter(
                x=entry_rows["date"],
                y=entry_rows["low"] * 0.985,
                mode="markers",
                name="進場訊號",
                marker=dict(
                    symbol="triangle-up",
                    size=12,
                    color="#38BDF8",
                    line=dict(color="#F8FAFC", width=1),
                ),
                text=hover_texts,
                hoverinfo="text",
            ),
            row=1,
            col=1,
        )

    exit_mask = plot_sig["exit_signal"].fillna(False).astype(bool)
    if exit_mask.any():
        exit_rows = plot_df.loc[exit_mask]
        fig.add_trace(
            go.Scatter(
                x=exit_rows["date"],
                y=exit_rows["high"] * 1.015,
                mode="markers",
                name="出場訊號",
                marker=dict(
                    symbol="triangle-down",
                    size=11,
                    color="#F472B6",
                    line=dict(color="#F8FAFC", width=1),
                ),
                hovertemplate="<b>出場訊號</b><br>日期: %{x|%Y-%m-%d}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    # 4. Horizontal Price Lines for Latest Signal (Entry, Stop Loss, 2R TP)
    latest_sig = extract_latest_signal(df, signals)
    if latest_sig is not None:
        ep = latest_sig["entry_price"]
        sl = latest_sig["stop_loss"]
        tp = latest_sig["take_profit_2r"]
        sig_dt_str = latest_sig["signal_date"].strftime("%m/%d")

        fig.add_hline(
            y=tp,
            row=1,
            col=1,
            line_color="#FBBF24",
            line_width=1.4,
            line_dash="dash",
            annotation_text=f"2R 目標 {format_price(tp)}",
            annotation_position="top right",
            annotation_font=dict(color="#FBBF24", size=11),
        )
        fig.add_hline(
            y=ep,
            row=1,
            col=1,
            line_color="#38BDF8",
            line_width=1.4,
            line_dash="dash",
            annotation_text=f"進場 {format_price(ep)} ({sig_dt_str})",
            annotation_position="top left",
            annotation_font=dict(color="#38BDF8", size=11),
        )
        fig.add_hline(
            y=sl,
            row=1,
            col=1,
            line_color="#EF4444",
            line_width=1.4,
            line_dash="dot",
            annotation_text=f"停損 {format_price(sl)}",
            annotation_position="bottom right",
            annotation_font=dict(color="#FCA5A5", size=11),
        )

    # 5. Volume Bars
    vol_colors = np.where(plot_df["close"] >= plot_df["open"], "rgba(239,68,68,0.65)", "rgba(16,185,129,0.65)")
    fig.add_trace(
        go.Bar(
            x=plot_df["date"],
            y=plot_df["volume"] / 1000.0,
            name="成交量(張)",
            marker_color=vol_colors,
            showlegend=False,
            hovertemplate="成交量: %{y:,.0f} 張<extra></extra>",
        ),
        row=2,
        col=1,
    )

    # 6. Mobile-optimized layout & non-trading day rangebreaks
    fig.update_xaxes(
        rangebreaks=[dict(values=missing_date_strs)],
        rangeslider_visible=False,
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.08)",
        tickformat="%m/%d",
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.1)",
        side="right",
        row=1,
        col=1,
    )
    fig.update_yaxes(
        showgrid=False,
        side="right",
        title_text="張",
        title_font=dict(size=10, color="#94A3B8"),
        row=2,
        col=1,
    )

    fig.update_layout(
        title=dict(
            text=f"{symbol} {stock_name} — {strategy_label}",
            font=dict(size=14, color="#F8FAFC"),
            x=0.01,
            y=0.98,
        ),
        template="plotly_dark",
        paper_bgcolor="#131A2A",
        plot_bgcolor="#0B0F19",
        dragmode="pan",
        hovermode="x unified",
        height=500,
        margin=dict(l=8, r=48, t=58, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0.0,
            font=dict(size=11, color="#CBD5E1"),
            bgcolor="rgba(19, 26, 42, 0.65)",
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar Controls (All Filters & Settings Inside st.sidebar)
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ⚙️ 策略與風控設定")

    pool_mode = st.radio(
        "標的池範圍",
        options=["精選高流動性 5 檔 (快速)", "完整 30 檔流動性標的池", "自訂觀察清單"],
        index=0,
    )

    extra_raw = st.text_input(
        "額外加入台股代號 (逗號分隔)",
        value="",
        placeholder="例: 2303, 6669, 8069.TWO",
    )
    extra_list = [s.strip() for s in extra_raw.split(",") if s.strip()]
    full_pool = get_stock_pool(extra_symbols=extra_list if extra_list else None)
    pool_by_symbol: dict[str, dict[str, Any]] = {item["symbol"]: item for item in full_pool}

    if pool_mode == "精選高流動性 5 檔 (快速)":
        selected_symbols = list(DEFAULT_FAST_SYMBOLS)
        for item in full_pool:
            if item["symbol"] not in {d["symbol"] for d in DEFAULT_STOCK_POOL} and item["symbol"] not in selected_symbols:
                selected_symbols.append(item["symbol"])
    elif pool_mode == "完整 30 檔流動性標的池":
        selected_symbols = [item["symbol"] for item in full_pool]
    else:
        all_options = [item["symbol"] for item in full_pool]
        selected_symbols = st.multiselect(
            "選擇觀察標的",
            options=all_options,
            default=DEFAULT_FAST_SYMBOLS,
            format_func=lambda s: f"{s} {pool_by_symbol[s]['name']}",
        )
        if not selected_symbols:
            selected_symbols = list(DEFAULT_FAST_SYMBOLS)

    st.divider()
    st.markdown("### 🎯 啟用策略")
    enabled_strategy_keys: list[str] = []
    for key, label, _ in STRATEGY_REGISTRY:
        if st.checkbox(label, value=True, key=f"toggle_{key}"):
            enabled_strategy_keys.append(key)
    if not enabled_strategy_keys:
        st.warning("至少需啟用一個策略，已自動啟用全部策略。")
        enabled_strategy_keys = [k for k, _, _ in STRATEGY_REGISTRY]

    st.divider()
    st.markdown("### 💰 資金與回測參數")
    data_period = st.selectbox("歷史資料區間", options=["1y", "2y", "3y", "5y"], index=1)
    initial_capital = st.number_input(
        "初始資金 (TWD)",
        min_value=100_000,
        max_value=100_000_000,
        value=1_000_000,
        step=100_000,
    )
    risk_pct_sidebar = st.slider(
        "單筆風險比例 (%)",
        min_value=0.25,
        max_value=3.0,
        value=1.0,
        step=0.25,
    )
    commission_discount = st.slider(
        "券商手續費折數 (0.6 = 6折)",
        min_value=0.1,
        max_value=1.0,
        value=0.6,
        step=0.05,
    )
    partial_tp_ratio = st.slider(
        "2R 達標分批獲利比例",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
    )
    use_ema20_trailing = st.checkbox("啟用 20EMA 移動停利出場", value=True)
    entry_mode = st.selectbox(
        "進場撮合模式 (T+1)",
        options=["open", "trigger"],
        index=0,
        format_func=lambda m: "隔日開盤價 (open)" if m == "open" else "隔日觸價單 (trigger)",
    )
    radar_lookback = st.selectbox(
        "雷達訊號掃描視窗",
        options=[1, 5, 10, 20],
        index=0,
        format_func=lambda d: "今日最新 (1日)" if d == 1 else f"近 {d} 個交易日",
    )
    force_chips_offline = st.checkbox("模擬籌碼離線降級模式", value=False)

    if st.button("🔄 清除快取並重新抓取資料", use_container_width=True):
        cached_load_stock_data.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="hero-header">
        <div class="hero-title">📈 台股職業交易員量化雷達</div>
        <div class="hero-subtitle">VCP 波動收縮 ・ 強勢回檔 ・ 法人籌碼共振 ｜ 嚴格無未來函數 T+1 回測 & 1% 風控試算</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Load Market Data & Run Backtests
# ---------------------------------------------------------------------------

bt_config = BacktestConfig(
    initial_capital=float(initial_capital),
    commission_discount=float(commission_discount),
    risk_per_trade=float(risk_pct_sidebar) / 100.0,
    partial_tp_ratio=float(partial_tp_ratio),
    use_ema20_trailing=bool(use_ema20_trailing),
    entry_mode=str(entry_mode),
)

active_strategies = build_strategies(enabled_strategy_keys)

stock_frames: dict[str, pd.DataFrame] = {}
load_errors: list[str] = []
any_chips_offline = False

with st.spinner(f"載入 {len(selected_symbols)} 檔台股行情與三大法人籌碼資料..."):
    for sym in selected_symbols:
        try:
            df = load_with_attrs(
                symbol=sym,
                period=data_period,
                force_chips_offline=force_chips_offline,
            )
            if not df.empty:
                stock_frames[sym] = df
                if df.attrs.get("chips_offline", False):
                    any_chips_offline = True
        except Exception as exc:
            load_errors.append(f"{sym}: {exc}")

if any_chips_offline:
    st.markdown(
        '<div class="offline-banner">⚠️ 籌碼資料暫離線，籌碼共振策略已自動降級</div>',
        unsafe_allow_html=True,
    )

if load_errors:
    with st.expander(f"部分標的載入失敗 ({len(load_errors)} 檔)", expanded=False):
        for err in load_errors:
            st.caption(err)

if not stock_frames:
    st.error("目前無法載入任何股票資料，請檢查網路連線或於側邊欄切換標的池。")
    st.stop()

# Run backtests across all loaded stocks x active strategies
# results_map[strat_key][symbol] = BacktestResult
results_map: dict[str, dict[str, BacktestResult]] = {key: {} for key, _, _ in active_strategies}
for key, label, strat in active_strategies:
    for sym, df in stock_frames.items():
        try:
            results_map[key][sym] = run_backtest(df=df, strategy=strat, config=bt_config)
        except Exception as exc:
            st.warning(f"策略 {label} 於 {sym} 回測失敗：{exc}")

# Initialize session state for selected inspection stock & strategy
loaded_symbols = list(stock_frames.keys())
if st.session_state.get("selected_symbol") not in stock_frames:
    st.session_state["selected_symbol"] = loaded_symbols[0]
if st.session_state.get("selected_strategy") not in enabled_strategy_keys:
    st.session_state["selected_strategy"] = enabled_strategy_keys[0]


# ---------------------------------------------------------------------------
# Section (a): 三大策略績效排行榜 KPI 卡片
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="section-header">
        <div class="section-title">🏆 (a) 三大策略績效排行榜</div>
        <span class="section-badge">觀察池 {len(loaded_symbols)} 檔 ・ {data_period}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

kpi_scope = st.radio(
    "績效統計範圍",
    options=["全觀察清單合計", f"當前檢視個股 ({st.session_state['selected_symbol']})"],
    horizontal=True,
    label_visibility="collapsed",
)

leaderboard_rows: list[dict[str, Any]] = []
for key, label, strat in active_strategies:
    if kpi_scope == "全觀察清單合計":
        res_list = list(results_map[key].values())
    else:
        cur_sym = st.session_state["selected_symbol"]
        res_list = [results_map[key][cur_sym]] if cur_sym in results_map[key] else []

    agg = aggregate_strategy_metrics(res_list)
    leaderboard_rows.append(
        {
            "key": key,
            "label": label,
            "description": getattr(strat, "description", ""),
            **agg,
        }
    )

# Sort by Expectancy (R) then Total Return descending
leaderboard_rows.sort(
    key=lambda x: (
        x["expectancy_r"] if math.isfinite(x["expectancy_r"]) else -999.0,
        x["total_return"] if math.isfinite(x["total_return"]) else -999.0,
    ),
    reverse=True,
)

for idx, row in enumerate(leaderboard_rows, start=1):
    is_top = idx == 1
    card_cls = "kpi-card kpi-card-top" if is_top else "kpi-card"
    rank_cls = "rank-pill rank-pill-1" if is_top else "rank-pill"
    rank_txt = f"#{idx} 冠軍策略" if is_top else f"#{idx}"
    degraded_html = (
        '<span class="degraded-pill">降級模式</span>'
        if (row["key"] == "chips" and any_chips_offline)
        else ""
    )

    exp_cls = value_color_class(row["expectancy_r"])
    ret_cls = value_color_class(row["total_return"])
    mdd_cls = "val-neg" if row["max_drawdown"] > 0 else ""

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="kpi-header">
                <div class="kpi-title-group">
                    <span class="{rank_cls}">{rank_txt}</span>
                    <span class="strategy-name">{row['label']}</span>
                    {degraded_html}
                </div>
                <span style="font-size:0.78rem; color:#94A3B8;">總交易 {row['total_trades']} 筆</span>
            </div>
            <div class="kpi-grid">
                <div class="kpi-metric">
                    <div class="kpi-label">期望值 (Expectancy)</div>
                    <div class="kpi-value {exp_cls}">{format_r(row['expectancy_r'])}</div>
                </div>
                <div class="kpi-metric">
                    <div class="kpi-label">總報酬率</div>
                    <div class="kpi-value {ret_cls}">{format_pct(row['total_return'])}</div>
                </div>
                <div class="kpi-metric">
                    <div class="kpi-label">勝率 (Win Rate)</div>
                    <div class="kpi-value val-cyan">{format_pct(row['win_rate'], signed=False)}</div>
                </div>
                <div class="kpi-metric">
                    <div class="kpi-label">獲利因子 (PF)</div>
                    <div class="kpi-value">{format_ratio(row['profit_factor'])}</div>
                </div>
                <div class="kpi-metric">
                    <div class="kpi-label">平均賺賠比</div>
                    <div class="kpi-value">{format_ratio(row['avg_win_loss_ratio'])}</div>
                </div>
                <div class="kpi-metric">
                    <div class="kpi-label">最大回撤 (MDD)</div>
                    <div class="kpi-value {mdd_cls}">-{format_pct(row['max_drawdown'], signed=False)}</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Section (b): 今日觸發訊號雷達清單
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="section-header">
        <div class="section-title">📡 (b) 今日觸發訊號雷達清單</div>
        <span class="section-badge">依 20 日均成交值排序</span>
    </div>
    """,
    unsafe_allow_html=True,
)

radar_items: list[dict[str, Any]] = []
for sym, df in stock_frames.items():
    meta = pool_by_symbol.get(
        sym,
        {"symbol": sym, "name": sym, "has_stock_futures": False, "sector": "自選"},
    )
    avg_turnover = float(df["avg_turnover_20d"].iloc[-1]) if not df.empty else 0.0
    last_close = float(df["close"].iloc[-1]) if not df.empty else 0.0

    for key, label, _ in active_strategies:
        res = results_map[key].get(sym)
        if res is None:
            continue
        latest = extract_latest_signal(df, res.signals)
        if latest is not None and latest["bars_ago"] < radar_lookback:
            radar_items.append(
                {
                    "symbol": sym,
                    "name": meta["name"],
                    "has_stock_futures": bool(meta.get("has_stock_futures", False)),
                    "sector": meta.get("sector", ""),
                    "strategy_key": key,
                    "strategy_label": label,
                    "signal_date": latest["signal_date"],
                    "is_today": latest["is_today"],
                    "bars_ago": latest["bars_ago"],
                    "entry_price": latest["entry_price"],
                    "stop_loss": latest["stop_loss"],
                    "take_profit_2r": latest["take_profit_2r"],
                    "avg_turnover_20d": avg_turnover,
                    "last_close": last_close,
                }
            )

# Sort descending by avg_turnover_20d
radar_items.sort(key=lambda x: x["avg_turnover_20d"], reverse=True)

if not radar_items:
    st.info(
        f"目前掃描視窗（{'今日最新' if radar_lookback == 1 else f'近 {radar_lookback} 個交易日'}）內無新觸發訊號。"
        "您可於左側邊欄放寬「雷達訊號掃描視窗」或切換至「完整 30 檔流動性標的池」，或直接點選下方個股檢視圖表。"
    )
    # Fallback liquidity list sorted by avg_turnover_20d so user can still one-tap inspect
    fallback_rows = sorted(
        [
            {
                "symbol": sym,
                "name": pool_by_symbol.get(sym, {"name": sym})["name"],
                "has_stock_futures": bool(pool_by_symbol.get(sym, {}).get("has_stock_futures", False)),
                "avg_turnover_20d": float(df["avg_turnover_20d"].iloc[-1]),
                "close": float(df["close"].iloc[-1]),
            }
            for sym, df in stock_frames.items()
        ],
        key=lambda x: x["avg_turnover_20d"],
        reverse=True,
    )
    for item in fallback_rows[:5]:
        fut_badge = '<span class="futures-badge">個股期</span>' if item["has_stock_futures"] else ""
        c1, c2 = st.columns([3.2, 1.3])
        with c1:
            st.markdown(
                f"""
                <div class="radar-card">
                    <div class="radar-top" style="margin-bottom:0;">
                        <div>
                            <span class="stock-title">{item['symbol']} {item['name']}</span>{fut_badge}
                        </div>
                        <span style="font-size:0.82rem; color:#94A3B8;">
                            收盤 {format_price(item['close'])} ｜ 20日均量值 {format_turnover_twd(item['avg_turnover_20d'])}
                        </span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            if st.button("檢視圖表", key=f"fallback_btn_{item['symbol']}", use_container_width=True):
                st.session_state["selected_symbol"] = item["symbol"]
                st.rerun()
else:
    for idx, item in enumerate(radar_items):
        fut_badge = '<span class="futures-badge">個股期</span>' if item["has_stock_futures"] else ""
        when_label = "今日觸發" if item["is_today"] else f"{item['signal_date'].strftime('%m/%d')} ({item['bars_ago']}日前)"
        card_cls = "radar-card radar-card-active" if item["is_today"] else "radar-card"

        st.markdown(
            f"""
            <div class="{card_cls}">
                <div class="radar-top">
                    <div>
                        <span class="stock-title">{item['symbol']} {item['name']}</span>{fut_badge}
                        <span style="font-size:0.75rem; color:#94A3B8; margin-left:0.4rem;">{when_label}</span>
                    </div>
                    <span class="strat-tag">{item['strategy_label']}</span>
                </div>
                <div class="radar-grid">
                    <div class="kpi-metric">
                        <div class="kpi-label">進場價</div>
                        <div class="kpi-value val-cyan">{format_price(item['entry_price'])}</div>
                    </div>
                    <div class="kpi-metric">
                        <div class="kpi-label">停損價</div>
                        <div class="kpi-value val-neg">{format_price(item['stop_loss'])}</div>
                    </div>
                    <div class="kpi-metric">
                        <div class="kpi-label">2R 目標價</div>
                        <div class="kpi-value val-amber">{format_price(item['take_profit_2r'])}</div>
                    </div>
                    <div class="kpi-metric">
                        <div class="kpi-label">20日均成交值</div>
                        <div class="kpi-value">{format_turnover_twd(item['avg_turnover_20d'])}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button(
            f"🔎 檢視 {item['symbol']} {item['name']}（{item['strategy_label']}）K線與部位試算",
            key=f"radar_pick_{idx}_{item['symbol']}_{item['strategy_key']}",
            use_container_width=True,
        ):
            st.session_state["selected_symbol"] = item["symbol"]
            st.session_state["selected_strategy"] = item["strategy_key"]
            st.rerun()


# ---------------------------------------------------------------------------
# Section (c): Plotly 互動日 K 線圖
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="section-header">
        <div class="section-title">📊 (c) Plotly 互動日 K 線圖</div>
        <span class="section-badge">自動隱藏休市跳空 ・ 支援觸控拖曳</span>
    </div>
    """,
    unsafe_allow_html=True,
)

ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([1.4, 1.4, 1.0])
with ctrl_c1:
    picked_symbol = st.selectbox(
        "檢視標的",
        options=loaded_symbols,
        index=loaded_symbols.index(st.session_state["selected_symbol"]),
        format_func=lambda s: f"{s} {pool_by_symbol.get(s, {'name': s})['name']}",
    )
    st.session_state["selected_symbol"] = picked_symbol

with ctrl_c2:
    strat_label_map = {k: lbl for k, lbl, _ in active_strategies}
    picked_strategy = st.selectbox(
        "套用策略標記",
        options=enabled_strategy_keys,
        index=enabled_strategy_keys.index(st.session_state["selected_strategy"]),
        format_func=lambda k: strat_label_map[k],
    )
    st.session_state["selected_strategy"] = picked_strategy

with ctrl_c3:
    chart_bars = st.selectbox(
        "K線顯示區間",
        options=[60, 120, 250, 0],
        index=1,
        format_func=lambda n: "全部" if n == 0 else f"近 {n} 日",
    )

focus_df = stock_frames[picked_symbol]
focus_meta = pool_by_symbol.get(picked_symbol, {"name": picked_symbol, "has_stock_futures": False})
focus_result = results_map[picked_strategy].get(picked_symbol)

if focus_result is not None:
    fig = build_candlestick_figure(
        df=focus_df,
        signals=focus_result.signals,
        symbol=picked_symbol,
        stock_name=focus_meta["name"],
        strategy_label=strat_label_map[picked_strategy],
        lookback_bars=chart_bars,
    )
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displayModeBar": True,
            "displaylogo": False,
            "responsive": True,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        },
    )
else:
    st.warning("該標的與策略組合無可用的回測與訊號資料。")


# ---------------------------------------------------------------------------
# Section (d): 單筆 1% 風控部位試算器
# ---------------------------------------------------------------------------

st.markdown(
    """
    <div class="section-header">
        <div class="section-title">🧮 (d) 單筆 1% 風控部位試算器</div>
        <span class="section-badge">以損定倉 ・ 整張 + 零股精算</span>
    </div>
    """,
    unsafe_allow_html=True,
)

latest_focus_sig = (
    extract_latest_signal(focus_df, focus_result.signals)
    if focus_result is not None
    else None
)

last_close_val = float(focus_df["close"].iloc[-1])
if latest_focus_sig is not None:
    default_entry = round(latest_focus_sig["entry_price"], 2)
    default_stop = round(latest_focus_sig["stop_loss"], 2)
    sig_source_text = (
        f"已自動帶入 **{picked_symbol} {focus_meta['name']}**｜**{strat_label_map[picked_strategy]}** "
        f"最新訊號（{latest_focus_sig['signal_date'].strftime('%Y-%m-%d')}）"
    )
else:
    default_entry = round(last_close_val, 2)
    default_stop = round(max(0.01, last_close_val * 0.95), 2)
    sig_source_text = (
        f"**{picked_symbol} {focus_meta['name']}** 於 **{strat_label_map[picked_strategy]}** "
        "尚無歷史觸發訊號，已暫代最新收盤價與預設 5% 停損（可手動微調）。"
    )

# Sync widget state directly when selected (symbol, strategy) or sidebar defaults change
sync_token = f"{picked_symbol}:{picked_strategy}:{default_entry}:{default_stop}"
if st.session_state.get("sizer_sync_token") != sync_token:
    st.session_state["sizer_sync_token"] = sync_token
    st.session_state["sizer_entry_input"] = float(default_entry)
    st.session_state["sizer_stop_input"] = float(default_stop)

sidebar_risk_token = f"{float(initial_capital)}:{float(risk_pct_sidebar)}"
if st.session_state.get("sizer_sidebar_token") != sidebar_risk_token:
    st.session_state["sizer_sidebar_token"] = sidebar_risk_token
    st.session_state["sizer_capital_input"] = float(initial_capital)
    st.session_state["sizer_risk_input"] = float(risk_pct_sidebar)

st.caption(sig_source_text)

in_c1, in_c2 = st.columns(2)
with in_c1:
    calc_capital = st.number_input(
        "總資金 (TWD)",
        min_value=10_000.0,
        max_value=500_000_000.0,
        step=50_000.0,
        key="sizer_capital_input",
    )

    calc_entry = st.number_input(
        "進場價 (Entry Price)",
        min_value=0.01,
        max_value=100_000.0,
        step=0.5,
        format="%.2f",
        key="sizer_entry_input",
    )

with in_c2:
    calc_risk_pct = st.number_input(
        "單筆風險比例 (%)",
        min_value=0.1,
        max_value=10.0,
        step=0.1,
        format="%.2f",
        key="sizer_risk_input",
    )

    calc_stop = st.number_input(
        "停損價 (Stop Loss)",
        min_value=0.01,
        max_value=100_000.0,
        step=0.5,
        format="%.2f",
        key="sizer_stop_input",
    )

if calc_entry <= calc_stop:
    st.error("⚠️ 進場價必須嚴格大於停損價，請調整價格後再試算。")
else:
    sizing = calculate_position_size(
        capital=float(calc_capital),
        risk_pct=float(calc_risk_pct) / 100.0,
        entry_price=float(calc_entry),
        stop_loss=float(calc_stop),
    )
    pos_ratio_pct = (sizing["position_value"] / calc_capital) * 100.0 if calc_capital > 0 else 0.0
    tp_2r_price = calc_entry + 2.0 * sizing["risk_per_share"]
    est_2r_profit = sizing["shares"] * 2.0 * sizing["risk_per_share"]
    stop_dist_pct = (sizing["risk_per_share"] / calc_entry) * 100.0 if calc_entry > 0 else 0.0

    st.markdown(
        f"""
        <div class="sizer-grid">
            <div class="sizer-card sizer-card-highlight">
                <div class="kpi-label">建議買進部位（整張 + 零股）</div>
                <div class="sizer-big val-cyan">{sizing['lots']:,} 張 + {sizing['odd_shares']:,} 股</div>
                <div class="sizer-sub">總股數：{sizing['shares']:,} 股</div>
            </div>
            <div class="sizer-card">
                <div class="kpi-label">投入部位總金額</div>
                <div class="sizer-big">NT$ {sizing['position_value']:,.0f}</div>
                <div class="sizer-sub">佔總資金 {pos_ratio_pct:.1f}%</div>
            </div>
            <div class="sizer-card">
                <div class="kpi-label">實際單筆最大風險金額</div>
                <div class="sizer-big val-neg">NT$ {sizing['risk_amount']:,.0f}</div>
                <div class="sizer-sub">
                    風險上限 NT$ {sizing['max_risk_budget']:,.0f} ｜ 每股風險 {sizing['risk_per_share']:.2f} ({stop_dist_pct:.2f}%)
                </div>
            </div>
            <div class="sizer-card">
                <div class="kpi-label">2R 目標價與預估毛利</div>
                <div class="sizer-big val-amber">{format_price(tp_2r_price)}</div>
                <div class="sizer-sub">達 2R 預估毛利：+NT$ {est_2r_profit:,.0f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
