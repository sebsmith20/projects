"""External market data and news fetcher (yfinance + RSS) to avoid overloading T212."""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import feedparser
import requests

try:
    import yfinance as yf  # type: ignore[import-untyped]
except (ImportError, OSError) as exc:
    yf = None  # type: ignore[assignment]
    logging.getLogger(__name__).warning(
        "yfinance unavailable (%s); using pure-Python Yahoo Finance HTTP + RSS fallback.",
        exc,
    )

logger = logging.getLogger(__name__)

CATALYST_KEYWORDS = (
    "earnings",
    "guidance",
    "revenue",
    "acquisition",
    "merger",
    "buyout",
    "fda",
    "sec ",
    "investigation",
    "downgrade",
    "upgrade",
    "layoff",
    "dividend",
    "stock split",
    "bankruptcy",
    "beat",
    "miss",
)


def t212_to_yahoo_symbol(t212_ticker: str) -> str:
    """Best-effort mapping from Trading 212 ticker (e.g. AAPL_US_EQ) to Yahoo symbol."""
    parts = t212_ticker.split("_")
    if not parts:
        return t212_ticker
    base = parts[0]
    if len(parts) >= 2:
        suffix = parts[1].upper()
        if suffix in {"L", "LN"}:
            return f"{base}.L"
        if suffix in {"DE", "GY"}:
            return f"{base}.DE"
        if suffix in {"PA", "FP"}:
            return f"{base}.PA"
    return base


def load_watchlist(watchlist_path: Path) -> list[dict[str, Any]]:
    if not watchlist_path.exists():
        logger.warning("Watchlist not found at %s; using empty watchlist.", watchlist_path)
        return []
    data = json.loads(watchlist_path.read_text(encoding="utf-8"))
    return list(data.get("tickers", []))


def fetch_rss_news(yahoo_symbol: str, limit: int = 5) -> list[dict[str, str]]:
    """Fetch recent headlines from Yahoo Finance RSS feed."""
    url = (
        f"https://feeds.finance.yahoo.com/rss/2.0/headline"
        f"?s={yahoo_symbol}&region=US&lang=en-US"
    )
    try:
        feed = feedparser.parse(url)
        items: list[dict[str, str]] = []
        for entry in feed.entries[:limit]:
            items.append(
                {
                    "title": str(entry.get("title", "")).strip(),
                    "published": str(entry.get("published", "")).strip(),
                    "link": str(entry.get("link", "")).strip(),
                }
            )
        return items
    except Exception as exc:
        logger.debug("RSS fetch failed for %s: %s", yahoo_symbol, exc)
        return []


import math
import statistics


def _compute_sma(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def _compute_ema(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    k = 2.0 / (period + 1)
    ema = sum(values[:period]) / period
    for v in values[period:]:
        ema = (v * k) + (ema * (1.0 - k))
    return ema


def _ols_slope(values: list[float]) -> float:
    """Ordinary least squares linear regression slope per bar over `values`."""
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    denom = sum((i - x_mean) ** 2 for i in range(n))
    if denom <= 0:
        return 0.0
    num = sum((i - x_mean) * (values[i] - y_mean) for i in range(n))
    return num / denom


def _ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        return []
    if period <= 1 or len(values) < period:
        return list(values)
    k = 2.0 / (period + 1)
    ema = sum(values[:period]) / period
    out = [ema] * period
    for v in values[period:]:
        ema = (v * k) + (ema * (1.0 - k))
        out.append(ema)
    return out


def _vslrt_strength(slope_price: float, slope_vol_up: float, slope_vol_dn: float) -> int:
    """Exact LonesomeTheBlue VSLRT 3-tier volume support strength (+3..+1 bullish, -3..-1 bearish, 0 flat)."""
    if slope_price > 0:
        if slope_vol_up > 0:
            return 3 if slope_vol_up > slope_vol_dn else 2
        return 1
    if slope_price < 0:
        if slope_vol_dn > 0:
            return -3 if slope_vol_up < slope_vol_dn else -2
        return -1
    return 0


def _compute_vslrt_details(
    closes: list[float],
    volumes: list[float],
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    len1: int = 20,
    len2: int = 50,
    lookback: int = 252,
) -> dict[str, Any]:
    """Exact port of LonesomeTheBlue's Pine Script v4 'Volume-Supported Linear Regression Trend' (VSLRT).

    - Short-term columns: `slope_price * len1` where `slope_price = linreg(close, len1, 0) - linreg(close, len1, 1)`
    - Long-term line:     `slope_price_lt * len2` where `slope_price_lt = linreg(close, len2, 0) - linreg(close, len2, 1)`
    - Buy/Sell volume split via exact candle wick/body `_rate(cond)` formula:
        tw = high - max(open, close)
        bw = min(open, close) - low
        body = abs(close - open)
        _rate(cond) = 0.5 * (tw + bw + (2 * body if cond else 0)) / (tw + bw + body)
    - Overbought/oversold state: compares normalized short-term trend % (`short_term / close * 100`)
      against its trailing `lookback`-bar distribution, requiring BOTH a genuine trend (`|%| > 2.0`)
      AND a historical extreme (`|z| >= 1.8`).
    """
    len1 = max(int(len1), 5)
    len2 = max(int(len2), 5)
    if len(closes) < len1:
        return {}

    max_bars = lookback + max(len1, len2) + 5
    c_win = closes[-max_bars:]
    n = len(c_win)
    v_win = volumes[-n:] if len(volumes) >= n else ([0.0] * (n - len(volumes)) + list(volumes))

    has_ohlc = (
        opens is not None
        and highs is not None
        and lows is not None
        and len(opens) >= n
        and len(highs) >= n
        and len(lows) >= n
    )
    o_win = opens[-n:] if has_ohlc and opens is not None else [c_win[0]] + c_win[:-1]
    h_win = highs[-n:] if has_ohlc and highs is not None else [max(o_win[i], c_win[i]) for i in range(n)]
    l_win = lows[-n:] if has_ohlc and lows is not None else [min(o_win[i], c_win[i]) for i in range(n)]

    # Exact Pine Script buy/sell volume decomposition
    delta_up: list[float] = []
    delta_dn: list[float] = []
    for i in range(n):
        o = o_win[i]
        h = h_win[i]
        l_ = l_win[i]
        c = c_win[i]
        vol = v_win[i]
        tw = max(0.0, h - max(o, c))
        bw = max(0.0, min(o, c) - l_)
        body = abs(c - o)
        denom = tw + bw + body
        if denom > 0:
            rate_up = 0.5 * (tw + bw + (2.0 * body if o <= c else 0.0)) / denom
            rate_dn = 0.5 * (tw + bw + (2.0 * body if o > c else 0.0)) / denom
        else:
            rate_up = 0.5
            rate_dn = 0.5
        delta_up.append(vol * rate_up)
        delta_dn.append(vol * rate_dn)

    # Short-term trend series (len1 = 20 columns)
    st_pct_series: list[float] = []
    st_raw_last = 0.0
    for end_idx in range(len1, n + 1):
        seg = c_win[end_idx - len1 : end_idx]
        slope_p = _ols_slope(seg)
        st_val = slope_p * len1
        st_raw_last = st_val
        px = seg[-1]
        st_pct_series.append((st_val / px) * 100.0 if px > 0 else 0.0)

    if not st_pct_series:
        return {}

    st_pct = st_pct_series[-1]
    slope_p_st = st_raw_last / len1
    slope_vol_up_st = _ols_slope(delta_up[-len1:])
    slope_vol_dn_st = _ols_slope(delta_dn[-len1:])
    st_strength = _vslrt_strength(slope_p_st, slope_vol_up_st, slope_vol_dn_st)

    # Long-term trend series (len2 = 50 orange/blue line)
    lt_pct_series: list[float] = []
    lt_raw: float | None = None
    lt_pct: float | None = None
    lt_strength: int | None = None
    if n >= len2:
        for end_idx in range(len2, n + 1):
            seg_lt = c_win[end_idx - len2 : end_idx]
            slope_lt = _ols_slope(seg_lt)
            lt_val = slope_lt * len2
            lt_raw = lt_val
            px_lt = seg_lt[-1]
            lt_pct_series.append((lt_val / px_lt) * 100.0 if px_lt > 0 else 0.0)
        lt_pct = lt_pct_series[-1]
        slope_p_lt = (lt_raw or 0.0) / len2
        slope_vol_up_lt = _ols_slope(delta_up[-len2:])
        slope_vol_dn_lt = _ols_slope(delta_dn[-len2:])
        lt_strength = _vslrt_strength(slope_p_lt, slope_vol_up_lt, slope_vol_dn_lt)

    def _series_z(series: list[float]) -> float:
        hist = series[-lookback:]
        if len(hist) < 20:
            return 0.0
        mean_h = sum(hist) / len(hist)
        var_h = sum((x - mean_h) ** 2 for x in hist) / len(hist)
        std_h = math.sqrt(var_h)
        return (series[-1] - mean_h) / std_h if std_h > 1e-6 else 0.0

    st_z = _series_z(st_pct_series)
    lt_z = _series_z(lt_pct_series) if lt_pct_series else None

    # Rough-area oversold / overbought matching TradingView VSLRT charts:
    # Catches deep LT(50) orange/blue line extremes (even as ST(20) bars shrink/turn)
    # as well as ST(20) column extremes in the rough oversold/overbought zone.
    is_lt_oversold = lt_pct is not None and lt_z is not None and lt_pct < -1.5 and lt_z <= -1.1
    is_st_oversold = st_pct < -1.5 and st_z <= -1.4
    is_lt_overbought = lt_pct is not None and lt_z is not None and lt_pct > 1.5 and lt_z >= 1.1
    is_st_overbought = st_pct > 1.5 and st_z >= 1.4

    if is_lt_oversold or is_st_oversold:
        state = "oversold"
        z_score = min(st_z, lt_z) if lt_z is not None else st_z
    elif is_lt_overbought or is_st_overbought:
        state = "overbought"
        z_score = max(st_z, lt_z) if lt_z is not None else st_z
    elif (lt_pct if lt_pct is not None else st_pct) >= 0:
        state = "bullish"
        z_score = lt_z if lt_z is not None else st_z
    else:
        state = "bearish"
        z_score = lt_z if lt_z is not None else st_z

    return {
        "vslrt_slope_pct": round(st_pct, 2),
        "vslrt_z": round(z_score, 2),
        "vslrt_state": state,
        "vslrt_st_val": round(st_raw_last, 3),
        "vslrt_st_strength": st_strength,
        "vslrt_lt_val": round(lt_raw, 3) if lt_raw is not None else None,
        "vslrt_lt_pct": round(lt_pct, 2) if lt_pct is not None else None,
        "vslrt_lt_z": round(lt_z, 2) if lt_z is not None else None,
        "vslrt_lt_strength": lt_strength,
    }


def _compute_vslrt(
    closes: list[float],
    volumes: list[float],
    period: int = 20,
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
    lookback: int = 252,
) -> tuple[float | None, float | None, str | None]:
    """Return (short_term_trend_pct, z_score, state) from the exact LonesomeTheBlue VSLRT."""
    det = _compute_vslrt_details(
        closes=closes,
        volumes=volumes,
        opens=opens,
        highs=highs,
        lows=lows,
        len1=period,
        len2=50,
        lookback=lookback,
    )
    if not det:
        return None, None, None
    return det["vslrt_slope_pct"], det["vslrt_z"], det["vslrt_state"]


def _compute_rsi(closes: list[float], period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(d, 0.0) for d in deltas[:period]]
    losses = [max(-d, 0.0) for d in deltas[:period]]
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period

    for d in deltas[period:]:
        avg_gain = (avg_gain * (period - 1) + max(d, 0.0)) / period
        avg_loss = (avg_loss * (period - 1) + max(-d, 0.0)) / period

    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _compute_technicals(
    closes: list[float],
    volumes: list[float],
    opens: list[float] | None = None,
    highs: list[float] | None = None,
    lows: list[float] | None = None,
) -> dict[str, Any]:
    if not closes:
        return {}
    price = closes[-1]
    sma20 = _compute_sma(closes, 20)
    sma50 = _compute_sma(closes, 50)
    sma100 = _compute_sma(closes, 100)
    sma200 = _compute_sma(closes, 200)
    ema20 = _compute_ema(closes, 20)
    ema100 = _compute_ema(closes, 100)
    ema200 = _compute_ema(closes, 200)
    rsi14 = _compute_rsi(closes, 14)
    vslrt_det = _compute_vslrt_details(
        closes, volumes, opens=opens, highs=highs, lows=lows, len1=20, len2=50
    )
    vslrt_slope = vslrt_det.get("vslrt_slope_pct")
    vslrt_z = vslrt_det.get("vslrt_z")
    vslrt_state = vslrt_det.get("vslrt_state")

    # Rough-area tolerance: within 3.5% above or anywhere below the 100/200 EMA/SMA
    long_mas = [m for m in (sma100, sma200, ema100, ema200) if m is not None and m > 0]
    ma_buy_opp = any(price <= m * 1.035 for m in long_mas)

    high_52w = max(closes[-252:])
    low_52w = min(closes[-252:])
    pct_from_52w_high = ((price - high_52w) / high_52w) * 100.0 if high_52w else None

    ret_5d = ((price - closes[-6]) / closes[-6]) * 100.0 if len(closes) >= 6 and closes[-6] else None
    ret_20d = ((price - closes[-21]) / closes[-21]) * 100.0 if len(closes) >= 21 and closes[-21] else None
    ret_1y = ((price - closes[-252]) / closes[-252]) * 100.0 if len(closes) >= 252 and closes[-252] else None
    ret_5y = ((price - closes[0]) / closes[0]) * 100.0 if len(closes) >= 750 and closes[0] else None

    vol_ratio = None
    if len(volumes) >= 21:
        avg_vol20 = sum(volumes[-21:-1]) / 20.0
        if avg_vol20 > 0:
            vol_ratio = volumes[-1] / avg_vol20

    vol_20d_ann = None
    if len(closes) >= 22:
        daily_rets = [
            (closes[i] - closes[i - 1]) / closes[i - 1]
            for i in range(len(closes) - 20, len(closes))
            if closes[i - 1] > 0
        ]
        if len(daily_rets) >= 2:
            vol_20d_ann = statistics.stdev(daily_rets) * math.sqrt(252) * 100.0

    return {
        "rsi_14": round(rsi14, 1) if rsi14 is not None else None,
        "sma_20": round(sma20, 2) if sma20 is not None else None,
        "sma_50": round(sma50, 2) if sma50 is not None else None,
        "sma_100": round(sma100, 2) if sma100 is not None else None,
        "sma_200": round(sma200, 2) if sma200 is not None else None,
        "ema_20": round(ema20, 2) if ema20 is not None else None,
        "ema_100": round(ema100, 2) if ema100 is not None else None,
        "ema_200": round(ema200, 2) if ema200 is not None else None,
        "ma_buy_opp": ma_buy_opp,
        "vslrt_slope_pct": vslrt_slope,
        "vslrt_z": vslrt_z,
        "vslrt_state": vslrt_state,
        "vslrt_st_val": vslrt_det.get("vslrt_st_val"),
        "vslrt_st_strength": vslrt_det.get("vslrt_st_strength"),
        "vslrt_lt_val": vslrt_det.get("vslrt_lt_val"),
        "vslrt_lt_pct": vslrt_det.get("vslrt_lt_pct"),
        "vslrt_lt_strength": vslrt_det.get("vslrt_lt_strength"),
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "pct_from_52w_high": round(pct_from_52w_high, 2) if pct_from_52w_high is not None else None,
        "return_5d_pct": round(ret_5d, 2) if ret_5d is not None else None,
        "return_20d_pct": round(ret_20d, 2) if ret_20d is not None else None,
        "return_1y_pct": round(ret_1y, 2) if ret_1y is not None else None,
        "return_5y_pct": round(ret_5y, 2) if ret_5y is not None else None,
        "volume_ratio_20d": round(vol_ratio, 2) if vol_ratio is not None else None,
        "volatility_20d_pct": round(vol_20d_ann, 1) if vol_20d_ann is not None else None,
    }


_THREAD_LOCAL = threading.local()
_HISTORY_CACHE_LOCK = threading.Lock()
_HISTORY_5Y_CACHE: dict[tuple[str, str], tuple[list[float], list[float], str | None]] = {}
_EARNINGS_CACHE_LOCK = threading.Lock()
_EARNINGS_CACHE: dict[tuple[str, str], int | None] = {}
_FUNDAMENTALS_CACHE_LOCK = threading.Lock()
_FUNDAMENTALS_CACHE: dict[tuple[str, str], dict[str, Any]] = {}
_TECH_4H_CACHE_LOCK = threading.Lock()
_TECH_4H_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_TECH_4H_TTL_SECONDS = 1800.0  # 30 minutes


def _aggregate_hourly_to_4h(
    timestamps: list[int],
    closes: list[float | None],
    volumes: list[float | None],
) -> tuple[list[float], list[float]]:
    """Aggregate hourly bars into UTC 4-hour candles (last close, summed volume per 4h bucket)."""
    buckets: list[tuple[tuple[int, int, int, int], float, float]] = []
    bucket_idx: dict[tuple[int, int, int, int], int] = {}

    for i, ts in enumerate(timestamps):
        if i >= len(closes) or closes[i] is None:
            continue
        c = float(closes[i])
        if not math.isfinite(c) or c <= 0:
            continue
        v = float(volumes[i]) if (i < len(volumes) and volumes[i] is not None) else 0.0
        if not math.isfinite(v) or v < 0:
            v = 0.0

        dt = datetime.fromtimestamp(int(ts), tz=timezone.utc)
        key = (dt.year, dt.month, dt.day, dt.hour // 4)
        pos = bucket_idx.get(key)
        if pos is None:
            bucket_idx[key] = len(buckets)
            buckets.append((key, c, v))
        else:
            prev_key, _prev_c, prev_v = buckets[pos]
            buckets[pos] = (prev_key, c, prev_v + v)

    return [b[1] for b in buckets], [b[2] for b in buckets]


def _compute_4h_technicals(closes_4h: list[float], volumes_4h: list[float]) -> dict[str, Any]:
    """Compute RSI-14, 20/100/200 EMAs, ma_buy_opp, and VSLRT on 4-hour candles."""
    if len(closes_4h) < 15:
        return {}
    price = closes_4h[-1]
    ema20 = _compute_ema(closes_4h, 20)
    ema100 = _compute_ema(closes_4h, 100)
    ema200 = _compute_ema(closes_4h, 200)
    rsi14 = _compute_rsi(closes_4h, 14)
    vslrt_slope, vslrt_z, vslrt_state = _compute_vslrt(closes_4h, volumes_4h, period=20)

    long_emas = [m for m in (ema100, ema200) if m is not None and m > 0]
    ma_buy_opp = any(price <= m * 1.035 for m in long_emas)
    buy_signal = bool(
        ma_buy_opp
        or vslrt_state == "oversold"
        or (rsi14 is not None and rsi14 <= 40.0)
    )
    overbought = bool(
        vslrt_state == "overbought"
        or (rsi14 is not None and rsi14 >= 68.0)
    )

    return {
        "timeframe": "4h",
        "bars_4h": len(closes_4h),
        "rsi_14": round(rsi14, 1) if rsi14 is not None else None,
        "ema_20": round(ema20, 2) if ema20 is not None else None,
        "ema_100": round(ema100, 2) if ema100 is not None else None,
        "ema_200": round(ema200, 2) if ema200 is not None else None,
        "ma_buy_opp": ma_buy_opp,
        "vslrt_slope_pct": vslrt_slope,
        "vslrt_z": vslrt_z,
        "vslrt_state": vslrt_state,
        "buy_signal": buy_signal,
        "overbought": overbought,
    }


def fetch_4h_technicals(yahoo_symbol: str) -> dict[str, Any]:
    """Fetch 1h Yahoo Finance bars, aggregate into 4-hour candles, and compute 4h indicators (30m TTL cache)."""
    if not yahoo_symbol or yahoo_symbol.startswith("^") or "=" in yahoo_symbol:
        return {}
    now_ts = time.time()
    with _TECH_4H_CACHE_LOCK:
        cached = _TECH_4H_CACHE.get(yahoo_symbol)
        if cached is not None and (now_ts - cached[0]) < _TECH_4H_TTL_SECONDS:
            return dict(cached[1])

    tech_4h: dict[str, Any] = {}
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}"
    for rng in ("6mo", "60d"):
        try:
            sess = _get_http_session()
            resp = sess.get(url, params={"range": rng, "interval": "60m"}, timeout=8)
            if not resp.ok:
                continue
            data = resp.json()
            result = (data.get("chart", {}).get("result") or [None])[0]
            if not result:
                continue
            timestamps = result.get("timestamp") or []
            quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
            raw_closes = quote.get("close") or []
            raw_volumes = quote.get("volume") or []
            closes_4h, volumes_4h = _aggregate_hourly_to_4h(timestamps, raw_closes, raw_volumes)
            if len(closes_4h) >= 15:
                tech_4h = _compute_4h_technicals(closes_4h, volumes_4h)
                break
        except Exception as exc:
            logger.debug("4h chart fetch (%s) failed for %s: %s", rng, yahoo_symbol, exc)

    with _TECH_4H_CACHE_LOCK:
        _TECH_4H_CACHE[yahoo_symbol] = (now_ts, dict(tech_4h))
    return tech_4h


def evaluate_mtf_buy_setup(
    daily_tech: dict[str, Any] | None,
    tech_4h: dict[str, Any] | None,
) -> str:
    """Classify BUY timing with Daily (1d) as primary driver (~75-80%) and 4-Hour (4h) as timing refinement (~20-25%)."""
    d = daily_tech or {}
    h = tech_4h or {}

    d_rsi = d.get("rsi_14")
    d_buy = bool(
        d.get("ma_buy_opp")
        or d.get("vslrt_state") == "oversold"
        or (d_rsi is not None and float(d_rsi) <= 45.0)
    )
    d_ob = bool(
        d.get("vslrt_state") == "overbought"
        or (d_rsi is not None and float(d_rsi) >= 68.0)
    )

    h_rsi = h.get("rsi_14")
    h_buy = bool(
        h.get("buy_signal")
        or h.get("ma_buy_opp")
        or h.get("vslrt_state") == "oversold"
        or (h_rsi is not None and float(h_rsi) <= 40.0)
    )
    h_ob = bool(
        h.get("overbought")
        or h.get("vslrt_state") == "overbought"
        or (h_rsi is not None and float(h_rsi) >= 68.0)
    )

    # Daily is the primary gate:
    if d_ob:
        return "WAIT_OVERBOUGHT"
    if d_buy and h_buy:
        return "STRONG_BUY_ZONE"
    if d_buy and h_ob:
        return "DAILY_DIP_WAIT_4H"
    if d_buy:
        return "DAILY_DIP_ENTRY"
    # Daily is neutral — 4h only acts as a secondary timing cue (or overbought caution):
    if h_ob:
        return "WAIT_OVERBOUGHT"
    if h_buy:
        return "4H_DIP_ENTRY"
    return "NEUTRAL"


def _get_http_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "Mozilla/5.0 (compatible; t212-analyst/1.0)"})
        _THREAD_LOCAL.session = sess
    return sess


def _extract_raw_float(obj: Any, key: str) -> float | None:
    if not isinstance(obj, dict):
        return None
    val = obj.get(key)
    if isinstance(val, dict):
        val = val.get("raw")
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def fetch_fundamentals(yahoo_symbol: str) -> dict[str, Any]:
    """Fetch key fundamental quality metrics (Fwd P/E, Rev Growth, Margin, D/E, Div Yield), cached once per UTC day."""
    if not yahoo_symbol or yahoo_symbol.startswith("^") or "=" in yahoo_symbol:
        return {}
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cache_key = (yahoo_symbol, today_utc)
    with _FUNDAMENTALS_CACHE_LOCK:
        if cache_key in _FUNDAMENTALS_CACHE:
            return dict(_FUNDAMENTALS_CACHE[cache_key])

    fund: dict[str, Any] = {}
    try:
        sess = _get_http_session()
        resp = sess.get(
            f"https://query1.finance.yahoo.com/v10/finance/quoteSummary/{yahoo_symbol}",
            params={"modules": "financialData,defaultKeyStatistics,summaryDetail"},
            timeout=4,
        )
        if resp.ok:
            res = (resp.json().get("quoteSummary", {}).get("result") or [None])[0] or {}
            fin = res.get("financialData") or {}
            stats = res.get("defaultKeyStatistics") or {}
            detail = res.get("summaryDetail") or {}

            fwd_pe = _extract_raw_float(stats, "forwardPE") or _extract_raw_float(detail, "forwardPE")
            rev_g = _extract_raw_float(fin, "revenueGrowth")
            margin = _extract_raw_float(fin, "profitMargins")
            dte = _extract_raw_float(fin, "debtToEquity")
            div_y = _extract_raw_float(detail, "dividendYield")

            if fwd_pe is not None and 0 < fwd_pe < 500:
                fund["forward_pe"] = round(fwd_pe, 1)
            if rev_g is not None:
                fund["rev_growth_pct"] = round(rev_g * 100.0, 1)
            if margin is not None:
                fund["profit_margin_pct"] = round(margin * 100.0, 1)
            if dte is not None and dte >= 0:
                fund["debt_to_equity"] = round(dte, 1)
            if div_y is not None and 0 < div_y < 0.5:
                fund["dividend_yield_pct"] = round(div_y * 100.0, 2)
    except Exception as exc:
        logger.debug("Fundamentals lookup skipped for %s: %s", yahoo_symbol, exc)

    with _FUNDAMENTALS_CACHE_LOCK:
        stale = [k for k in _FUNDAMENTALS_CACHE if k[1] != today_utc]
        for k in stale:
            _FUNDAMENTALS_CACHE.pop(k, None)
        _FUNDAMENTALS_CACHE[cache_key] = dict(fund)
    return fund


def get_cached_closes(yahoo_symbol: str) -> list[float]:
    """Return cached daily closing prices for a symbol if present in the 5y history cache."""
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with _HISTORY_CACHE_LOCK:
        entry = _HISTORY_5Y_CACHE.get((yahoo_symbol, today_utc))
        if entry is not None:
            return list(entry[0])
        for (sym, _dt), val in _HISTORY_5Y_CACHE.items():
            if sym == yahoo_symbol:
                return list(val[0])
    return []


def compute_return_correlation(
    closes_a: list[float],
    closes_b: list[float],
    window: int = 60,
) -> float | None:
    """Compute Pearson correlation of daily percentage returns over the last `window` sessions."""
    n = min(len(closes_a), len(closes_b), window + 1)
    if n < 16:
        return None
    ca = closes_a[-n:]
    cb = closes_b[-n:]
    ra: list[float] = []
    rb: list[float] = []
    for i in range(1, n):
        if ca[i - 1] > 0 and cb[i - 1] > 0:
            ra.append((ca[i] - ca[i - 1]) / ca[i - 1])
            rb.append((cb[i] - cb[i - 1]) / cb[i - 1])
    if len(ra) < 15:
        return None
    mean_a = sum(ra) / len(ra)
    mean_b = sum(rb) / len(rb)
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    var_a = sum((x - mean_a) ** 2 for x in ra)
    var_b = sum((y - mean_b) ** 2 for y in rb)
    if var_a <= 0 or var_b <= 0:
        return None
    r = cov / math.sqrt(var_a * var_b)
    return round(max(-1.0, min(1.0, r)), 2)


def compute_high_correlations(
    target_symbols: list[str],
    held_symbols: list[str],
    closes_by_symbol: dict[str, list[float]] | None = None,
    threshold: float = 0.80,
    window: int = 60,
) -> dict[str, list[tuple[str, float]]]:
    """Map each target symbol to held symbols whose 60d return correlation is >= `threshold`."""
    closes_map = closes_by_symbol or {}
    out: dict[str, list[tuple[str, float]]] = {}
    unique_held = list(dict.fromkeys(s for s in held_symbols if s))
    for sym in target_symbols:
        ca = closes_map.get(sym) or get_cached_closes(sym)
        if len(ca) < 16:
            continue
        matches: list[tuple[str, float]] = []
        for h in unique_held:
            if h == sym:
                continue
            cb = closes_map.get(h) or get_cached_closes(h)
            if len(cb) < 16:
                continue
            r = compute_return_correlation(ca, cb, window=window)
            if r is not None and r >= threshold:
                matches.append((h, r))
        if matches:
            matches.sort(key=lambda pair: -pair[1])
            out[sym] = matches
    return out


def fetch_upcoming_earnings_days(yahoo_symbol: str, window_days: int = 14) -> int | None:
    """Return days until next earnings if within `window_days` (cached once per UTC day)."""
    if not yahoo_symbol or yahoo_symbol.startswith("^"):
        return None
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cache_key = (yahoo_symbol, today_utc)
    with _EARNINGS_CACHE_LOCK:
        if cache_key in _EARNINGS_CACHE:
            return _EARNINGS_CACHE[cache_key]

    days_away: int | None = None
    try:
        sess = _get_http_session()
        resp = sess.get(
            f"https://query1.finance.yahoo.com/v10/finance/quoteSummary/{yahoo_symbol}",
            params={"modules": "calendarEvents"},
            timeout=4,
        )
        if resp.ok:
            res = (resp.json().get("quoteSummary", {}).get("result") or [None])[0] or {}
            edates = ((res.get("calendarEvents") or {}).get("earnings") or {}).get("earningsDate") or []
            now_ts = datetime.now(timezone.utc).timestamp()
            for item in edates:
                raw_ts = item.get("raw")
                if raw_ts is not None:
                    diff_days = int((float(raw_ts) - now_ts) // 86400)
                    if 0 <= diff_days <= window_days:
                        days_away = diff_days
                        break
    except Exception as exc:
        logger.debug("Earnings date lookup skipped for %s: %s", yahoo_symbol, exc)

    with _EARNINGS_CACHE_LOCK:
        stale = [k for k in _EARNINGS_CACHE if k[1] != today_utc]
        for k in stale:
            _EARNINGS_CACHE.pop(k, None)
        _EARNINGS_CACHE[cache_key] = days_away
    return days_away


_OHLC_CACHE_LOCK = threading.Lock()
_OHLC_CACHE: dict[tuple[str, str], tuple[list[float], list[float], list[float]]] = {}


def _fetch_chart_raw(
    yahoo_symbol: str, range_str: str
) -> tuple[list[float], list[float], str | None]:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{yahoo_symbol}"
    try:
        sess = _get_http_session()
        resp = sess.get(
            url,
            params={"range": range_str, "interval": "1d"},
            timeout=10,
        )
        if not resp.ok:
            logger.warning("Yahoo chart HTTP %s for %s", resp.status_code, yahoo_symbol)
            return [], [], None
        data = resp.json()
        result = (data.get("chart", {}).get("result") or [None])[0]
        if not result:
            return [], [], None

        currency = (result.get("meta") or {}).get("currency")
        quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
        raw_opens = quote.get("open") or []
        raw_highs = quote.get("high") or []
        raw_lows = quote.get("low") or []
        raw_closes = quote.get("close") or []
        raw_volumes = quote.get("volume") or []

        opens: list[float] = []
        highs: list[float] = []
        lows: list[float] = []
        closes: list[float] = []
        volumes: list[float] = []
        for idx, c in enumerate(raw_closes):
            if c is None:
                continue
            cf = float(c)
            closes.append(cf)
            vf = float(raw_volumes[idx]) if (idx < len(raw_volumes) and raw_volumes[idx] is not None) else 0.0
            volumes.append(vf)
            of = float(raw_opens[idx]) if (idx < len(raw_opens) and raw_opens[idx] is not None) else cf
            hf = float(raw_highs[idx]) if (idx < len(raw_highs) and raw_highs[idx] is not None) else max(of, cf)
            lf = float(raw_lows[idx]) if (idx < len(raw_lows) and raw_lows[idx] is not None) else min(of, cf)
            opens.append(of)
            highs.append(hf)
            lows.append(lf)

        if closes:
            with _OHLC_CACHE_LOCK:
                _OHLC_CACHE[(yahoo_symbol, range_str)] = (opens, highs, lows)
        return closes, volumes, currency
    except Exception as exc:
        logger.warning("Yahoo chart HTTP fetch failed for %s: %s", yahoo_symbol, exc)
        return [], [], None


def _fetch_chart_http(
    yahoo_symbol: str, range_str: str = "5y"
) -> tuple[float | None, float | None, float | None, float | None, dict[str, Any], str | None]:
    """Pure-Python Yahoo Finance v8 chart JSON fetch with daily 5y caching."""
    today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cache_key = (yahoo_symbol, today_utc)

    closes: list[float] = []
    volumes: list[float] = []
    opens: list[float] | None = None
    highs: list[float] | None = None
    lows: list[float] | None = None
    currency: str | None = None

    if range_str == "5y":
        with _HISTORY_CACHE_LOCK:
            cached = _HISTORY_5Y_CACHE.get(cache_key)
        if cached is not None:
            hist_closes, hist_vols, cached_ccy = cached
            d5_closes, d5_vols, d5_ccy = _fetch_chart_raw(yahoo_symbol, "5d")
            if d5_closes:
                closes = hist_closes + [d5_closes[-1]]
                volumes = hist_vols + ([d5_vols[-1]] if d5_vols else [])
                currency = d5_ccy or cached_ccy
                with _OHLC_CACHE_LOCK:
                    h_ohlc = _OHLC_CACHE.get((yahoo_symbol, "5y_hist"))
                    d5_ohlc = _OHLC_CACHE.get((yahoo_symbol, "5d"))
                if h_ohlc and d5_ohlc and d5_ohlc[0]:
                    opens = h_ohlc[0] + [d5_ohlc[0][-1]]
                    highs = h_ohlc[1] + [d5_ohlc[1][-1]]
                    lows = h_ohlc[2] + [d5_ohlc[2][-1]]

    if not closes:
        closes, volumes, currency = _fetch_chart_raw(yahoo_symbol, range_str)
        with _OHLC_CACHE_LOCK:
            ohlc = _OHLC_CACHE.get((yahoo_symbol, range_str))
        if ohlc and len(ohlc[0]) == len(closes):
            opens, highs, lows = ohlc
        if range_str == "5y" and len(closes) >= 2:
            with _HISTORY_CACHE_LOCK:
                # Prune prior days so cache stays bounded to today's universe
                stale = [k for k in _HISTORY_5Y_CACHE if k[1] != today_utc]
                for k in stale:
                    _HISTORY_5Y_CACHE.pop(k, None)
                _HISTORY_5Y_CACHE[cache_key] = (closes[:-1], volumes[:-1], currency)
            if opens and highs and lows:
                with _OHLC_CACHE_LOCK:
                    _OHLC_CACHE[(yahoo_symbol, "5y_hist")] = (opens[:-1], highs[:-1], lows[:-1])

    if not closes:
        return None, None, None, None, {}, None

    price = closes[-1]
    prev_close = closes[-2] if len(closes) >= 2 else None
    change_pct = (
        ((price - prev_close) / prev_close) * 100.0
        if prev_close
        else None
    )
    volume = volumes[-1] if volumes else None
    technicals = (
        _compute_technicals(closes, volumes, opens=opens, highs=highs, lows=lows)
        if len(closes) >= 5
        else {}
    )
    return price, prev_close, change_pct, volume, technicals, currency


MACRO_BENCHMARKS = {
    "^VIX": "VIX Volatility Index",
    "^TNX": "US 10Y Treasury Yield (%)",
    "DX-Y.NYB": "US Dollar Index (DXY)",
    "GBPUSD=X": "GBP/USD FX Rate",
    "GC=F": "Gold Futures",
    "CL=F": "WTI Crude Oil",
}


def fetch_macro_context() -> dict[str, Any]:
    """Fetch external macro indicators (VIX, 10Y Yield, DXY, GBP/USD, Gold, Oil) concurrently."""
    def _fetch_one(item: tuple[str, str]) -> dict[str, Any] | None:
        sym, label = item
        price, _prev, chg, _vol, _tech, _ccy = _fetch_chart_http(sym, range_str="5d")
        if price is None:
            return None
        return {
            "symbol": sym,
            "name": label,
            "value": round(price, 3),
            "change_pct": round(chg, 2) if chg is not None else None,
        }

    with ThreadPoolExecutor(max_workers=7) as pool:
        ind_future = list(pool.map(_fetch_one, MACRO_BENCHMARKS.items()))
        news_future = pool.submit(fetch_rss_news, "SPY", 3)
        indicators = [ind for ind in ind_future if ind is not None]
        macro_headlines = [n["title"] for n in news_future.result()]

    return {
        "indicators": indicators,
        "macro_headlines": macro_headlines,
    }


def fetch_symbol_snapshot(
    yahoo_symbol: str,
    t212_ticker: str | None = None,
    move_threshold_pct: float = 2.0,
    name: str | None = None,
    sector: str | None = None,
) -> dict[str, Any]:
    """Pull current price, daily % change, technicals (RSI/SMA/5y/vol), and recent news."""
    price, prev_close, change_pct, volume, technicals, currency = _fetch_chart_http(
        yahoo_symbol, range_str="5y"
    )

    if price is None and yf is not None:
        try:
            ticker = yf.Ticker(yahoo_symbol)
            hist = ticker.history(period="5y", interval="1d")
            if not hist.empty:
                closes = [float(x) for x in hist["Close"].dropna().tolist()]
                volumes = (
                    [float(x) for x in hist["Volume"].dropna().tolist()]
                    if "Volume" in hist
                    else []
                )
                if len(closes) >= 1:
                    price = closes[-1]
                if len(closes) >= 2:
                    prev_close = closes[-2]
                    if prev_close:
                        change_pct = ((price - prev_close) / prev_close) * 100.0
                volume = volumes[-1] if volumes else None
                technicals = _compute_technicals(closes, volumes)
        except Exception as exc:
            logger.warning("yfinance fetch error for %s: %s", yahoo_symbol, exc)

    news_items = fetch_rss_news(yahoo_symbol, limit=5)

    catalysts = [
        n["title"]
        for n in news_items
        if any(kw in n["title"].lower() for kw in CATALYST_KEYWORDS)
    ]

    recent_closes = get_cached_closes(yahoo_symbol)
    if price is not None:
        recent_closes = (recent_closes + [float(price)])[-65:]

    return {
        "yahoo_symbol": yahoo_symbol,
        "t212_ticker": t212_ticker,
        "name": name or yahoo_symbol,
        "sector": sector or "Other",
        "currency": currency,
        "price": round(price, 4) if price is not None else None,
        "prev_close": round(prev_close, 4) if prev_close is not None else None,
        "change_pct": round(change_pct, 2) if change_pct is not None else None,
        "volume": volume,
        "move_threshold_pct": move_threshold_pct,
        "technicals": technicals,
        "recent_closes": recent_closes,
        "news": news_items,
        "catalysts": catalysts,
    }


def collect_market_universe(
    positions: list[dict[str, Any]],
    watchlist: list[dict[str, Any]],
    default_threshold_pct: float = 2.0,
) -> list[dict[str, Any]]:
    """Build deduplicated universe of held tickers + watchlist tickers and fetch data."""
    targets: dict[str, dict[str, Any]] = {}

    for item in watchlist:
        t212_t = item.get("t212_ticker")
        ys = item.get("yahoo_symbol") or (t212_to_yahoo_symbol(t212_t) if t212_t else None)
        if not ys:
            continue
        targets[ys] = {
            "yahoo_symbol": ys,
            "t212_ticker": t212_t,
            "name": item.get("name") or ys,
            "sector": item.get("sector") or "Other",
            "move_threshold_pct": float(item.get("move_threshold_pct", default_threshold_pct)),
        }

    for pos in positions:
        t212_t = pos.get("ticker", "")
        if not t212_t:
            continue
        # Prefer explicit mapping from watchlist if present
        existing = next((v for v in targets.values() if v.get("t212_ticker") == t212_t), None)
        if existing:
            continue
        ys = t212_to_yahoo_symbol(t212_t)
        targets.setdefault(
            ys,
            {
                "yahoo_symbol": ys,
                "t212_ticker": t212_t,
                "name": ys,
                "sector": "Held Position",
                "move_threshold_pct": default_threshold_pct,
            },
        )

    def _fetch_target(target: dict[str, Any]) -> dict[str, Any]:
        return fetch_symbol_snapshot(
            yahoo_symbol=target["yahoo_symbol"],
            t212_ticker=target.get("t212_ticker"),
            move_threshold_pct=target["move_threshold_pct"],
            name=target.get("name"),
            sector=target.get("sector"),
        )

    target_list = list(targets.values())
    if not target_list:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(target_list))) as pool:
        return list(pool.map(_fetch_target, target_list))
