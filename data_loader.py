"""Taiwan stock market data loader with yfinance OHLCV, FinMind chips, and local TTL caching."""

from __future__ import annotations

import copy
import pickle
import re
import time
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent / ".cache"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
FINMIND_DATASET = "TaiwanStockInstitutionalInvestorsBuySell"
FINMIND_TIMEOUT_SECONDS = 6

STANDARD_COLUMNS: list[str] = [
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

DEFAULT_STOCK_POOL: list[dict[str, Any]] = [
    {"symbol": "2330", "name": "台積電", "market": "TW", "has_stock_futures": True, "sector": "半導體"},
    {"symbol": "2317", "name": "鴻海", "market": "TW", "has_stock_futures": True, "sector": "電子代工"},
    {"symbol": "2454", "name": "聯發科", "market": "TW", "has_stock_futures": True, "sector": "半導體"},
    {"symbol": "2382", "name": "廣達", "market": "TW", "has_stock_futures": True, "sector": "AI伺服器"},
    {"symbol": "3231", "name": "緯創", "market": "TW", "has_stock_futures": True, "sector": "AI伺服器"},
    {"symbol": "2308", "name": "台達電", "market": "TW", "has_stock_futures": True, "sector": "電源零組件"},
    {"symbol": "2603", "name": "長榮", "market": "TW", "has_stock_futures": True, "sector": "航運"},
    {"symbol": "2303", "name": "聯電", "market": "TW", "has_stock_futures": True, "sector": "半導體"},
    {"symbol": "2881", "name": "富邦金", "market": "TW", "has_stock_futures": True, "sector": "金融"},
    {"symbol": "2882", "name": "國泰金", "market": "TW", "has_stock_futures": True, "sector": "金融"},
    {"symbol": "2891", "name": "中信金", "market": "TW", "has_stock_futures": True, "sector": "金融"},
    {"symbol": "2886", "name": "兆豐金", "market": "TW", "has_stock_futures": True, "sector": "金融"},
    {"symbol": "2357", "name": "華碩", "market": "TW", "has_stock_futures": True, "sector": "電腦及週邊"},
    {"symbol": "2376", "name": "技嘉", "market": "TW", "has_stock_futures": True, "sector": "AI伺服器"},
    {"symbol": "2356", "name": "英業達", "market": "TW", "has_stock_futures": True, "sector": "AI伺服器"},
    {"symbol": "3711", "name": "日月光投控", "market": "TW", "has_stock_futures": True, "sector": "半導體"},
    {"symbol": "3034", "name": "聯詠", "market": "TW", "has_stock_futures": True, "sector": "半導體"},
    {"symbol": "2379", "name": "瑞昱", "market": "TW", "has_stock_futures": True, "sector": "半導體"},
    {"symbol": "2345", "name": "智邦", "market": "TW", "has_stock_futures": True, "sector": "網通"},
    {"symbol": "3017", "name": "奇鋐", "market": "TW", "has_stock_futures": True, "sector": "散熱模組"},
    {"symbol": "2609", "name": "陽明", "market": "TW", "has_stock_futures": True, "sector": "航運"},
    {"symbol": "2615", "name": "萬海", "market": "TW", "has_stock_futures": True, "sector": "航運"},
    {"symbol": "2618", "name": "長榮航", "market": "TW", "has_stock_futures": True, "sector": "航空"},
    {"symbol": "2412", "name": "中華電", "market": "TW", "has_stock_futures": True, "sector": "電信"},
    {"symbol": "1519", "name": "華城", "market": "TW", "has_stock_futures": True, "sector": "重電綠能"},
    {"symbol": "2301", "name": "光寶科", "market": "TW", "has_stock_futures": True, "sector": "電源零組件"},
    {"symbol": "2327", "name": "國巨", "market": "TW", "has_stock_futures": True, "sector": "被動元件"},
    {"symbol": "8069", "name": "元太", "market": "TWO", "has_stock_futures": True, "sector": "光電"},
    {"symbol": "5347", "name": "世界", "market": "TWO", "has_stock_futures": True, "sector": "半導體"},
    {"symbol": "6488", "name": "環球晶", "market": "TWO", "has_stock_futures": True, "sector": "半導體"},
]

_POOL_BY_SYMBOL: dict[str, dict[str, Any]] = {
    item["symbol"]: item for item in DEFAULT_STOCK_POOL
}


def _parse_symbol_and_market(symbol: str) -> tuple[str, Optional[str]]:
    """Parse a raw Taiwan stock symbol like '2330', '2330.TW', or '8069.TWO'."""
    cleaned = str(symbol).strip().upper()
    if not cleaned:
        raise ValueError("symbol must be a non-empty string")
    if cleaned.endswith(".TWO"):
        return cleaned[:-4], "TWO"
    if cleaned.endswith(".TW"):
        return cleaned[:-3], "TW"
    if cleaned in _POOL_BY_SYMBOL:
        return cleaned, _POOL_BY_SYMBOL[cleaned]["market"]
    return cleaned, None


def get_stock_pool(extra_symbols: Optional[Iterable[Any]] = None) -> list[dict[str, Any]]:
    """Return the default 30-stock pool, optionally extended with extra symbols."""
    pool: list[dict[str, Any]] = copy.deepcopy(DEFAULT_STOCK_POOL)
    if not extra_symbols:
        return pool

    existing = {item["symbol"] for item in pool}
    for entry in extra_symbols:
        if isinstance(entry, dict):
            raw_sym = entry.get("symbol", "")
            base_sym, inferred_market = _parse_symbol_and_market(raw_sym)
            if base_sym in existing:
                continue
            pool.append(
                {
                    "symbol": base_sym,
                    "name": str(entry.get("name", base_sym)),
                    "market": str(entry.get("market") or inferred_market or "TW").upper(),
                    "has_stock_futures": bool(entry.get("has_stock_futures", False)),
                    "sector": str(entry.get("sector", "自選")),
                }
            )
            existing.add(base_sym)
        else:
            raw_sym = str(entry).strip()
            if not raw_sym:
                continue
            base_sym, inferred_market = _parse_symbol_and_market(raw_sym)
            if base_sym in existing:
                continue
            pool.append(
                {
                    "symbol": base_sym,
                    "name": base_sym,
                    "market": inferred_market or "TW",
                    "has_stock_futures": False,
                    "sector": "自選",
                }
            )
            existing.add(base_sym)
    return pool


def _cache_file_path(base_symbol: str, market: Optional[str], period: str, force_chips_offline: bool) -> Path:
    safe_sym = re.sub(r"[^A-Za-z0-9_-]", "_", base_symbol)
    safe_period = re.sub(r"[^A-Za-z0-9_-]", "_", period)
    mkt_tag = market or "AUTO"
    mode_tag = "offline" if force_chips_offline else "online"
    return CACHE_DIR / f"{safe_sym}_{mkt_tag}_{safe_period}_{mode_tag}.pkl"


def _read_cache(cache_path: Path, cache_ttl_seconds: int) -> Optional[pd.DataFrame]:
    if cache_ttl_seconds <= 0 or not cache_path.exists():
        return None
    try:
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        if not isinstance(payload, dict):
            return None
        fetched_at = float(payload.get("fetched_at", 0.0))
        if (time.time() - fetched_at) > cache_ttl_seconds:
            return None
        df = payload.get("df")
        if not isinstance(df, pd.DataFrame) or list(df.columns) != STANDARD_COLUMNS:
            return None
        result = df.copy()
        result.attrs["chips_offline"] = bool(payload.get("chips_offline", True))
        return result
    except Exception:
        return None


def _write_cache(cache_path: Path, df: pd.DataFrame) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        payload = {
            "fetched_at": time.time(),
            "chips_offline": bool(df.attrs.get("chips_offline", False)),
            "df": df,
        }
        tmp_path = cache_path.with_suffix(".pkl.tmp")
        with tmp_path.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.replace(cache_path)
    except Exception:
        # Caching failure should never break data loading.
        pass


def _download_yf_v8_chart(yf_ticker: str, period: str) -> pd.DataFrame:
    """Fallback to Yahoo Finance v8 chart API when yfinance curl_cffi flakes."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_ticker}"
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        resp = requests.get(
            url,
            params={"range": period, "interval": "1d"},
            headers=headers,
            timeout=15,
        )
        if resp.status_code != 200:
            return pd.DataFrame()
        payload = resp.json()
        results = payload.get("chart", {}).get("result")
        if not results:
            return pd.DataFrame()
        res = results[0]
        timestamps = res.get("timestamp") or []
        quote_list = res.get("indicators", {}).get("quote") or []
        if not timestamps or not quote_list:
            return pd.DataFrame()
        q = quote_list[0]
        adj_list = res.get("indicators", {}).get("adjclose") or []
        adjclose = adj_list[0].get("adjclose") if adj_list else None

        df = pd.DataFrame(
            {
                "date": pd.to_datetime(timestamps, unit="s", utc=True)
                .tz_convert("Asia/Taipei")
                .tz_localize(None)
                .normalize(),
                "open": pd.to_numeric(q.get("open"), errors="coerce"),
                "high": pd.to_numeric(q.get("high"), errors="coerce"),
                "low": pd.to_numeric(q.get("low"), errors="coerce"),
                "close": pd.to_numeric(q.get("close"), errors="coerce"),
                "volume": pd.to_numeric(q.get("volume"), errors="coerce"),
            }
        )
        if adjclose is not None and len(adjclose) == len(df):
            adj_s = pd.to_numeric(adjclose, errors="coerce")
            ratio = (adj_s / df["close"]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
            for col in ("open", "high", "low", "close"):
                df[col] = (df[col] * ratio).astype(float)
        df["volume"] = df["volume"].astype(float)
        df = df.dropna(subset=["date", "open", "high", "low", "close", "volume"])
        df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()


def _download_yf_ohlcv(yf_ticker: str, period: str) -> pd.DataFrame:
    raw = None
    for attempt in range(2):
        try:
            if attempt == 0:
                raw = yf.download(
                    tickers=yf_ticker,
                    period=period,
                    interval="1d",
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                    timeout=15,
                )
            else:
                raw = yf.Ticker(yf_ticker).history(
                    period=period,
                    interval="1d",
                    auto_adjust=True,
                    timeout=15,
                )
            if raw is not None and not raw.empty:
                break
        except Exception:
            raw = None
        time.sleep(0.5)

    if raw is None or raw.empty:
        return _download_yf_v8_chart(yf_ticker, period)

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance >= 0.2.40 may return MultiIndex (Price, Ticker) or (Ticker, Price)
        lvl0 = [str(c).lower() for c in df.columns.get_level_values(0)]
        if "close" in lvl0 and "open" in lvl0:
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(-1)

    df = df.loc[:, ~pd.Index(df.columns).duplicated(keep="first")]
    df.columns = [str(c).strip().lower() for c in df.columns]

    required_ohlcv = ["open", "high", "low", "close", "volume"]
    missing = [col for col in required_ohlcv if col not in df.columns]
    if missing:
        return _download_yf_v8_chart(yf_ticker, period)

    df = df[required_ohlcv].copy()
    dates = pd.to_datetime(df.index, errors="coerce")
    if getattr(dates, "tz", None) is not None:
        dates = dates.tz_localize(None)
    df.insert(0, "date", dates.normalize())

    for col in required_ohlcv:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    df = df.dropna(subset=["date"] + required_ohlcv)
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    return df


def _fetch_finmind_chips(
    base_symbol: str,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> tuple[Optional[pd.DataFrame], bool]:
    """Fetch institutional buy/sell net shares from FinMind.

    Returns (chips_df_or_None, chips_offline_flag). Never raises.
    """
    params = {
        "dataset": FINMIND_DATASET,
        "data_id": base_symbol,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
    }
    try:
        resp = requests.get(FINMIND_URL, params=params, timeout=FINMIND_TIMEOUT_SECONDS)
        if resp.status_code != 200:
            return None, True
        body = resp.json()
        if not isinstance(body, dict) or body.get("status") != 200:
            return None, True
        records = body.get("data")
        if not records or not isinstance(records, list):
            return None, True

        raw = pd.DataFrame(records)
        required = {"date", "name", "buy", "sell"}
        if not required.issubset(raw.columns):
            return None, True

        raw["date"] = pd.to_datetime(raw["date"], errors="coerce").dt.tz_localize(None).dt.normalize()
        raw["buy"] = pd.to_numeric(raw["buy"], errors="coerce").fillna(0.0)
        raw["sell"] = pd.to_numeric(raw["sell"], errors="coerce").fillna(0.0)
        raw["net"] = raw["buy"] - raw["sell"]
        raw = raw.dropna(subset=["date"])
        if raw.empty:
            return None, True

        category_map = {
            "Foreign_Investor": "foreign_net",
            "Foreign_Dealer_Self": "foreign_net",
            "Investment_Trust": "trust_net",
            "Dealer_self": "dealer_net",
            "Dealer_Hedging": "dealer_net",
        }
        raw["bucket"] = raw["name"].map(category_map)
        mapped = raw.dropna(subset=["bucket"])
        if mapped.empty:
            return None, True

        pivoted = (
            mapped.pivot_table(
                index="date",
                columns="bucket",
                values="net",
                aggfunc="sum",
                fill_value=0.0,
            )
            .reset_index()
        )
        for col in ("foreign_net", "trust_net", "dealer_net"):
            if col not in pivoted.columns:
                pivoted[col] = 0.0
            pivoted[col] = pivoted[col].astype(float)

        return pivoted[["date", "foreign_net", "trust_net", "dealer_net"]], False
    except Exception:
        return None, True


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["close"].astype(float)
    volume = df["volume"].astype(float)

    df["ma5"] = close.rolling(window=5, min_periods=5).mean()
    df["ma20"] = close.rolling(window=20, min_periods=20).mean()
    df["ema20"] = close.ewm(span=20, adjust=False).mean()
    df["ma50"] = close.rolling(window=50, min_periods=50).mean()
    df["ma150"] = close.rolling(window=150, min_periods=150).mean()
    df["ma200"] = close.rolling(window=200, min_periods=200).mean()
    df["avg_turnover_20d"] = (close * volume).rolling(window=20, min_periods=1).mean()
    return df


def load_stock_data(
    symbol: str,
    period: str = "2y",
    use_cache: bool = True,
    cache_ttl_seconds: int = 3600,
    force_chips_offline: bool = False,
) -> pd.DataFrame:
    """Load standardized Taiwan stock daily OHLCV, institutional chips, and moving averages.

    Parameters
    ----------
    symbol : str
        Taiwan stock code (e.g. '2330', '2330.TW', '8069', '8069.TWO').
    period : str
        yfinance period string, default '2y'.
    use_cache : bool
        Whether to read/write the local TTL cache under /home/antigravity/.cache/.
    cache_ttl_seconds : int
        Cache time-to-live in seconds, default 3600.
    force_chips_offline : bool
        If True, skip FinMind request, zero-fill chip columns, and set df.attrs['chips_offline'] = True.

    Returns
    -------
    pd.DataFrame
        DataFrame with exact STANDARD_COLUMNS order, sorted ascending by date, RangeIndex.
        `df.attrs["chips_offline"]` is set to True if chips degraded/offline, else False.
    """
    base_symbol, market = _parse_symbol_and_market(symbol)
    cache_path = _cache_file_path(base_symbol, market, period, force_chips_offline)

    if use_cache:
        cached = _read_cache(cache_path, cache_ttl_seconds)
        if cached is not None:
            return cached

    markets_to_try = [market] if market is not None else ["TW", "TWO"]
    ohlcv_df = pd.DataFrame()
    for mkt in markets_to_try:
        ohlcv_df = _download_yf_ohlcv(f"{base_symbol}.{mkt}", period=period)
        if not ohlcv_df.empty:
            break

    if ohlcv_df.empty:
        raise ValueError(f"No OHLCV data returned by yfinance for symbol '{symbol}' (period='{period}').")

    if force_chips_offline:
        chips_df, chips_offline = None, True
    else:
        chips_df, chips_offline = _fetch_finmind_chips(
            base_symbol=base_symbol,
            start_date=ohlcv_df["date"].iloc[0],
            end_date=ohlcv_df["date"].iloc[-1],
        )

    if chips_df is not None and not chips_df.empty:
        merged = ohlcv_df.merge(chips_df, on="date", how="left")
        for col in ("foreign_net", "trust_net", "dealer_net"):
            merged[col] = merged[col].fillna(0.0).astype(float)
    else:
        merged = ohlcv_df.copy()
        merged["foreign_net"] = 0.0
        merged["trust_net"] = 0.0
        merged["dealer_net"] = 0.0
        chips_offline = True

    merged = _add_indicators(merged)
    merged = (
        merged[STANDARD_COLUMNS]
        .sort_values("date")
        .reset_index(drop=True)
    )
    merged.attrs["chips_offline"] = bool(chips_offline)

    if use_cache:
        _write_cache(cache_path, merged)

    return merged
