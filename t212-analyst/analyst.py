"""AI Analysis & Trade Recommendation Engine with cost-saving threshold gating."""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any

try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo  # type: ignore[no-redef]

import requests

from config import Settings

logger = logging.getLogger(__name__)


def _is_symbol_on_cooldown(
    sym: str,
    recent_briefings: list[dict[str, str]] | None,
    ref_now: datetime,
    cooldown_minutes: int,
) -> bool:
    if not recent_briefings or cooldown_minutes <= 0:
        return False
    ref_utc = ref_now.astimezone(ZoneInfo("UTC")) if ref_now.tzinfo else ref_now.replace(tzinfo=ZoneInfo("UTC"))
    prefix = f"{sym} "
    for ev in recent_briefings:
        reason = str(ev.get("trigger_reason") or "")
        if prefix not in reason and not reason.startswith(prefix):
            continue
        ts_raw = str(ev.get("timestamp") or "")
        try:
            ev_dt = datetime.fromisoformat(ts_raw)
            if ev_dt.tzinfo is None:
                ev_dt = ev_dt.replace(tzinfo=ZoneInfo("UTC"))
            age_min = (ref_utc - ev_dt.astimezone(ZoneInfo("UTC"))).total_seconds() / 60.0
            if 0.0 <= age_min < cooldown_minutes:
                return True
        except ValueError:
            continue
    return False


def evaluate_trigger(
    market_snapshots: list[dict[str, Any]],
    last_briefing_date: str | None,
    settings: Settings,
    now: datetime | None = None,
    todays_triggers: list[str] | None = None,
    recent_briefings: list[dict[str, str]] | None = None,
    positions: list[dict[str, Any]] | None = None,
) -> str | None:
    """Return a trigger reason string if an LLM analysis should run, else None."""
    reasons: list[str] = []
    tz = ZoneInfo(settings.market_timezone)
    local_now = now.astimezone(tz) if now else datetime.now(tz)
    today_str = local_now.strftime("%Y-%m-%d")

    if not settings.daily_summary_only:
        for snap in market_snapshots:
            sym = snap["yahoo_symbol"]
            if _is_symbol_on_cooldown(
                sym, recent_briefings, local_now, settings.event_trigger_cooldown_minutes
            ):
                continue
            chg = snap.get("change_pct")
            thresh = float(snap.get("move_threshold_pct", settings.price_move_threshold_pct))
            if chg is not None and abs(chg) >= thresh:
                reasons.append(f"{sym} moved {chg:+.2f}% (threshold +/-{thresh:.1f}%)")
            if snap.get("catalysts"):
                reasons.append(f"{sym} news catalyst: {snap['catalysts'][0][:80]}")
            tech = snap.get("technicals") or {}
            rsi = tech.get("rsi_14")
            if rsi is not None and (rsi <= 30 or rsi >= 70):
                state = "oversold" if rsi <= 30 else "overbought"
                reasons.append(f"{sym} RSI-14={rsi:.1f} ({state})")
            vslrt_state = tech.get("vslrt_state")
            vslrt_z = tech.get("vslrt_z")
            if vslrt_state in {"oversold", "overbought"} and vslrt_z is not None:
                reasons.append(f"{sym} VSLRT z={float(vslrt_z):+.1f} ({vslrt_state})")
            vol_ratio = tech.get("volume_ratio_20d")
            if vol_ratio is not None and vol_ratio >= 2.0:
                reasons.append(f"{sym} volume spike ({vol_ratio:.1f}x 20d avg)")
            tech_4h = snap.get("technicals_4h") or {}
            if tech_4h:
                from market_data import evaluate_mtf_buy_setup

                mtf = evaluate_mtf_buy_setup(tech, tech_4h)
                if mtf == "STRONG_BUY_ZONE":
                    reasons.append(
                        f"{sym} 4h+1d BUY confluence (4h RSI={tech_4h.get('rsi_14')}, VSLRT={tech_4h.get('vslrt_state')})"
                    )

        # Profit-taking trigger ONLY (never trigger sell on a drawdown)
        if positions and settings.profit_take_pct > 0:
            for pos in positions:
                ticker = str(pos.get("ticker") or "")
                if not ticker or _is_symbol_on_cooldown(
                    ticker, recent_briefings, local_now, settings.event_trigger_cooldown_minutes
                ):
                    continue
                avg_px = float(pos.get("averagePrice", 0) or 0)
                cur_px = float(pos.get("currentPrice", 0) or 0)
                if avg_px > 0 and cur_px > avg_px:
                    gain_pct = ((cur_px - avg_px) / avg_px) * 100.0
                    if gain_pct >= settings.profit_take_pct:
                        reasons.append(
                            f"{ticker} profit target +{gain_pct:.1f}% (>= +{settings.profit_take_pct:.0f}%)"
                        )

    if local_now.weekday() < 5:
        if todays_triggers is not None and settings.scheduled_briefing_times:
            # Check latest passed slot first so a late start doesn't fire an old morning slot
            for slot in sorted(settings.scheduled_briefing_times, reverse=True):
                try:
                    sh, sm = (int(x) for x in slot.split(":", 1))
                except ValueError:
                    continue
                if (local_now.hour, local_now.minute) >= (sh, sm):
                    slot_tag = f"[slot {slot}]"
                    if not any(slot_tag in t for t in todays_triggers):
                        reasons.insert(0, f"Scheduled briefing {slot_tag} ({today_str})")
                    break
        else:
            past_daily_time = (local_now.hour, local_now.minute) >= (
                settings.daily_summary_hour,
                settings.daily_summary_minute,
            )
            if past_daily_time and last_briefing_date != today_str:
                reasons.insert(0, f"Daily summary schedule ({today_str})")

    if not reasons:
        return None
    return "; ".join(reasons[:4])


def _extract_gbpusd_rate(macro_context: dict[str, Any] | None) -> float | None:
    if not macro_context:
        return None
    for ind in macro_context.get("indicators") or []:
        if ind.get("symbol") == "GBPUSD=X":
            try:
                val = float(ind.get("value", 0) or 0)
                if val > 0:
                    return val
            except (TypeError, ValueError):
                pass
    return None


def _build_snapshot_lookup(market_snapshots: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for m in market_snapshots:
        if m.get("t212_ticker"):
            lookup[str(m["t212_ticker"])] = m
        if m.get("yahoo_symbol"):
            lookup[str(m["yahoo_symbol"])] = m
    return lookup


def _infer_quote_currency(
    snap: dict[str, Any] | None,
    t212_ticker: str | None,
    yahoo_symbol: str | None,
) -> str | None:
    if snap and snap.get("currency"):
        return str(snap["currency"])
    t212 = str(t212_ticker or "")
    ys = str(yahoo_symbol or "")
    if t212.endswith("_US_EQ"):
        return "USD"
    if t212.endswith("_L_EQ") or ys.endswith(".L"):
        return "GBP"
    if ys and "." not in ys:
        return "USD"
    return None


def _convert_to_account_currency(
    price: float,
    quote_currency: str | None,
    account_currency: str,
    gbpusd_rate: float | None,
) -> float:
    if quote_currency == "GBp":
        price_src = price / 100.0
        src_ccy = "GBP"
    else:
        price_src = price
        src_ccy = (quote_currency or account_currency).upper()

    acct = account_currency.upper()
    if src_ccy == acct or not gbpusd_rate:
        return price_src
    if src_ccy == "USD" and acct == "GBP":
        return price_src / gbpusd_rate
    if src_ccy == "GBP" and acct == "USD":
        return price_src * gbpusd_rate
    return price_src


def _estimate_pending_buy_reserved(
    todays_proposals: list[dict[str, Any]] | None,
    snap_lookup: dict[str, dict[str, Any]],
    account_currency: str,
    gbpusd_rate: float | None,
) -> float:
    reserved = 0.0
    for prop in todays_proposals or []:
        if str(prop.get("status", "")).upper() != "PENDING":
            continue
        if str(prop.get("action", "")).upper() != "BUY":
            continue
        try:
            qty = float(prop.get("quantity", 0) or 0)
        except (TypeError, ValueError):
            continue
        if qty <= 0:
            continue
        t212 = prop.get("t212_ticker")
        ys = prop.get("yahoo_symbol")
        snap = snap_lookup.get(str(t212 or "")) or snap_lookup.get(str(ys or ""))
        otype = str(prop.get("order_type", "MARKET")).upper()
        lprice = prop.get("limit_price")
        quote_price: float | None = None
        if otype == "LIMIT" and lprice is not None:
            try:
                lp = float(lprice)
                if lp > 0:
                    quote_price = lp
            except (TypeError, ValueError):
                pass
        if quote_price is None and snap and snap.get("price") is not None:
            try:
                sp = float(snap["price"])
                if sp > 0:
                    quote_price = sp
            except (TypeError, ValueError):
                pass
        if quote_price is None:
            continue
        quote_ccy = _infer_quote_currency(snap, t212, ys)
        price_acct = _convert_to_account_currency(quote_price, quote_ccy, account_currency, gbpusd_rate)
        reserved += qty * price_acct
    return reserved


def _apply_dynamic_buy_sizing(
    raw: dict[str, Any],
    cash_data: dict[str, Any],
    market_snapshots: list[dict[str, Any]],
    settings: Settings,
    macro_context: dict[str, Any] | None = None,
    todays_proposals: list[dict[str, Any]] | None = None,
    positions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically size BUY trade ideas from available free cash and split across ideas."""
    ideas = raw.get("trade_ideas")
    if not isinstance(ideas, list) or not ideas:
        return raw

    buy_ideas = [i for i in ideas if str(i.get("action", "")).upper() == "BUY"]
    if not buy_ideas:
        return raw

    snap_lookup = _build_snapshot_lookup(market_snapshots)

    base_max_buys = max(1, int(getattr(settings, "max_buy_ideas", 5) or 5))
    burst_max_buys = max(base_max_buys, int(getattr(settings, "max_buy_ideas_burst", 10) or 10))
    if len(buy_ideas) > base_max_buys:
        def _is_strong_buy_setup(item: dict[str, Any]) -> bool:
            snap = snap_lookup.get(str(item.get("t212_ticker") or "")) or snap_lookup.get(
                str(item.get("yahoo_symbol") or "")
            )
            if not snap:
                return False
            tech = snap.get("technicals") or {}
            mtf = str(snap.get("mtf_buy") or tech.get("mtf_buy") or "").upper()
            if mtf in {"STRONG_BUY_ZONE", "DAILY_DIP_ENTRY"}:
                return True
            ma_opp = bool(tech.get("ma_buy_opp"))
            vslrt = str(tech.get("vslrt_state") or "").lower()
            rsi = tech.get("rsi_14")
            if ma_opp and vslrt == "oversold":
                return True
            if vslrt == "oversold" and rsi is not None and float(rsi) <= 38.0:
                return True
            return False

        def _buy_rank(pair: tuple[int, dict[str, Any]]) -> tuple[int, float, int]:
            idx, item = pair
            try:
                alloc = float(item.get("allocation_pct") or 0.0)
            except (TypeError, ValueError):
                alloc = 0.0
            strong_flag = 1 if _is_strong_buy_setup(item) else 0
            return (-strong_flag, -alloc, idx)

        ranked_buys = sorted(enumerate(buy_ideas), key=_buy_rank)
        kept: list[dict[str, Any]] = [item for _, item in ranked_buys[:base_max_buys]]
        for _, item in ranked_buys[base_max_buys:burst_max_buys]:
            if _is_strong_buy_setup(item):
                kept.append(item)
        kept_ids = {id(item) for item in kept}
        ideas = [
            i for i in ideas
            if str(i.get("action", "")).upper() != "BUY" or id(i) in kept_ids
        ]
        raw["trade_ideas"] = ideas
        buy_ideas = [i for i in ideas if str(i.get("action", "")).upper() == "BUY"]

    gbpusd_rate = _extract_gbpusd_rate(macro_context)
    free_cash = float(cash_data.get("free", 0.0) or 0.0)
    invested_cash = float(cash_data.get("invested", 0.0) or 0.0)
    total_portfolio = float(cash_data.get("total") or (free_cash + invested_cash) or 0.0)
    max_pos_value = (
        total_portfolio * (settings.max_position_weight_pct / 100.0)
        if positions is not None and settings.max_position_weight_pct > 0 and total_portfolio > 0
        else None
    )

    held_value_by_ticker: dict[str, float] = {}
    for pos in positions or []:
        pticker = str(pos.get("ticker") or "")
        if not pticker:
            continue
        pqty = float(pos.get("quantity", 0) or 0)
        ppx = float(pos.get("currentPrice", 0) or 0)
        psnap = snap_lookup.get(pticker)
        pccy = _infer_quote_currency(psnap, pticker, psnap.get("yahoo_symbol") if psnap else None)
        ppx_acct = _convert_to_account_currency(ppx, pccy, settings.account_currency, gbpusd_rate)
        held_value_by_ticker[pticker] = held_value_by_ticker.get(pticker, 0.0) + (pqty * ppx_acct)

    pending_reserved = _estimate_pending_buy_reserved(
        todays_proposals, snap_lookup, settings.account_currency, gbpusd_rate
    )
    available_cash = max(0.0, free_cash - pending_reserved)
    buffer_factor = max(0.0, 1.0 - (settings.cash_buffer_pct / 100.0))
    deployable_cash = available_cash * buffer_factor

    if deployable_cash < settings.min_trade_amount:
        for idea in buy_ideas:
            idea["quantity"] = 0.0
            idea["allocation_pct"] = 0.0
        return raw

    parsed_allocs: list[float | None] = []
    for idea in buy_ideas:
        raw_alloc = idea.get("allocation_pct")
        val: float | None = None
        if raw_alloc is not None:
            try:
                f = float(raw_alloc)
                if f > 0:
                    val = f
            except (TypeError, ValueError):
                pass
        parsed_allocs.append(val)

    equal_share = 100.0 / len(buy_ideas)
    allocs = [a if a is not None else equal_share for a in parsed_allocs]

    # If the cash pot is too small to fund all BUY ideas at >= min_trade_amount,
    # concentrate it onto the top-K highest-conviction BUY ideas so at least 1
    # real approvable order is generated instead of zeroing every BUY to 0.0 shares.
    max_affordable = max(1, int(deployable_cash // settings.min_trade_amount))
    if len(buy_ideas) > max_affordable:
        ranked_indices = sorted(
            range(len(buy_ideas)),
            key=lambda idx: (-allocs[idx], idx),
        )
        funded_set = set(ranked_indices[:max_affordable])
        allocs = [allocs[i] if i in funded_set else 0.0 for i in range(len(buy_ideas))]

    if settings.max_single_buy_pct > 0:
        min_pct_for_trade = (
            (settings.min_trade_amount / deployable_cash) * 100.0
            if deployable_cash > 0
            else 0.0
        )
        effective_max_pct = (
            max(settings.max_single_buy_pct, min_pct_for_trade)
            if max_affordable == 1
            else settings.max_single_buy_pct
        )
        allocs = [min(a, effective_max_pct) for a in allocs]

    total_alloc = sum(allocs)
    if total_alloc > 100.0 and total_alloc > 0:
        scale = 100.0 / total_alloc
        allocs = [a * scale for a in allocs]
    elif max_affordable == 1 and 0 < total_alloc < 100.0:
        # Ensure the single affordable BUY gets at least min_trade_amount if max_single_buy_pct allows
        for i, a in enumerate(allocs):
            if a > 0 and deployable_cash * (a / 100.0) < settings.min_trade_amount:
                allocs[i] = min(100.0, (settings.min_trade_amount / deployable_cash) * 100.0)

    for idea, alloc_pct in zip(buy_ideas, allocs):
        target_cash = deployable_cash * (alloc_pct / 100.0)
        t212 = idea.get("t212_ticker")
        ys = idea.get("yahoo_symbol")
        if max_pos_value is not None:
            cur_val = held_value_by_ticker.get(str(t212 or ""), 0.0)
            headroom = max(0.0, max_pos_value - cur_val)
            if headroom < target_cash:
                target_cash = headroom
                if deployable_cash > 0:
                    alloc_pct = (target_cash / deployable_cash) * 100.0

        if target_cash < settings.min_trade_amount:
            idea["quantity"] = 0.0
            idea["allocation_pct"] = 0.0
            continue

        snap = snap_lookup.get(str(t212 or "")) or snap_lookup.get(str(ys or ""))
        otype = str(idea.get("order_type", "MARKET")).upper()
        lprice = idea.get("limit_price")

        quote_price: float | None = None
        if otype == "LIMIT" and lprice is not None:
            try:
                lp = float(lprice)
                if lp > 0:
                    quote_price = lp
            except (TypeError, ValueError):
                pass
        if quote_price is None and snap and snap.get("price") is not None:
            try:
                sp = float(snap["price"])
                if sp > 0:
                    quote_price = sp
            except (TypeError, ValueError):
                pass

        if quote_price is None or quote_price <= 0:
            logger.warning("Cannot dynamically size BUY for %s: missing price.", t212 or ys)
            continue

        quote_ccy = _infer_quote_currency(snap, t212, ys)
        price_acct = _convert_to_account_currency(
            quote_price, quote_ccy, settings.account_currency, gbpusd_rate
        )
        if price_acct <= 0:
            continue

        qty = round(target_cash / price_acct, 4)
        if qty <= 0:
            idea["quantity"] = 0.0
            idea["allocation_pct"] = 0.0
            continue

        idea["quantity"] = qty
        idea["allocation_pct"] = round(alloc_pct, 1)
        idea["estimated_cost"] = round(qty * price_acct, 2)
        idea["account_currency"] = settings.account_currency
        idea["entry_price"] = round(quote_price, 4)

        tech = (snap or {}).get("technicals") or {}
        mtf_buy = (snap or {}).get("mtf_buy")
        tags: list[str] = []
        if mtf_buy == "STRONG_BUY_ZONE":
            tags.append("4h_1d_confluence")
        elif mtf_buy == "4H_DIP_ENTRY":
            tags.append("4h_dip")
        if tech.get("ma_buy_opp"):
            tags.append("maBuyOpp")
        if tech.get("vslrt_state") == "oversold":
            tags.append("vslrt_oversold")
        if (tech.get("return_5y_pct") or 0) >= 50.0:
            tags.append("compounder")
        if (tech.get("return_20d_pct") or 0) >= 5.0:
            tags.append("momentum")
        if not tags:
            tags.append("general")
        idea["signal_tags"] = ",".join(tags)

    return raw


def _select_sector_diversified_focus(
    market_snapshots: list[dict[str, Any]],
    held_tickers: set[str],
    limit: int = 20,
    rejected_penalties: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select focus tickers balancing live indicator setups across the whole watchlist and held positions."""
    penalties = rejected_penalties or {}

    def _rank_key(m: dict[str, Any]) -> tuple[float, int, float]:
        is_held = m.get("t212_ticker") in held_tickers
        has_cat = 1 if m.get("catalysts") else 0
        chg = abs(float(m.get("change_pct") or 0.0))
        tech = m.get("technicals") or {}

        ret5d = float(tech.get("return_5d_pct") or 0.0)
        ret20d = float(tech.get("return_20d_pct") or 0.0)
        ret1y = float(tech.get("return_1y_pct") or 0.0)
        ret5y = float(tech.get("return_5y_pct") or 0.0)

        rsi = tech.get("rsi_14")
        pct_52w = tech.get("pct_from_52w_high")
        px = m.get("price")
        sma50 = tech.get("sma_50")
        ma_buy_opp = bool(tech.get("ma_buy_opp"))
        vslrt_state = tech.get("vslrt_state")
        is_pullback = (
            ma_buy_opp
            or vslrt_state == "oversold"
            or (rsi is not None and float(rsi) <= 48.0)
            or (pct_52w is not None and float(pct_52w) <= -8.0)
            or (px is not None and sma50 is not None and float(px) < float(sma50))
        )

        # Live indicator quality is the primary driver (prevents mega-5y stocks from permanently dominating)
        indicator_score = 0.0
        if ma_buy_opp and vslrt_state == "oversold":
            indicator_score += 90.0
        else:
            if ma_buy_opp:
                indicator_score += 45.0
            if vslrt_state == "oversold":
                indicator_score += 40.0
        if is_held and vslrt_state == "overbought":
            indicator_score += 50.0  # Highlight held profit-take candidates
        if ret5y >= 50.0 and is_pullback:
            indicator_score += 20.0

        # Capped historical return & momentum bonuses so fresh setups rotate in dynamically
        hist_bonus = (
            min(max(ret5y, 0.0) * 0.08, 20.0)
            + min(max(ret1y, 0.0) * 0.12, 15.0)
            + min(max(ret20d, 0.0) * 0.8, 12.0)
            + min(max(ret5d, 0.0) * 0.8, 8.0)
        )

        ys = str(m.get("yahoo_symbol") or "")
        t212 = str(m.get("t212_ticker") or "")
        rej_pen = max(penalties.get(ys, 0.0), penalties.get(t212, 0.0))

        perf_score = indicator_score + hist_bonus + (12.0 if has_cat else 0.0) + min(chg * 1.5, 15.0) - rej_pen
        return (round(perf_score, 4), has_cat, chg)

    ranked = sorted(market_snapshots, key=_rank_key, reverse=True)
    selected: list[dict[str, Any]] = []
    selected_syms: set[str] = set()

    # 1. Reserve a bounded slice for top actionable held positions (so 80+ holdings never starve the watchlist)
    held_cap = min(3, max(1, limit // 3)) if held_tickers else 0
    for m in ranked:
        if len(selected) >= held_cap:
            break
        if m.get("t212_ticker") in held_tickers:
            selected.append(m)
            selected_syms.add(m["yahoo_symbol"])

    # 2. Group remaining snapshots by sector (preferring curated watchlist sectors over generic 'Held Position')
    # and pick round-robin so every sector's strongest live setup gets full detail
    by_sector: dict[str, list[dict[str, Any]]] = {}
    for m in ranked:
        if m["yahoo_symbol"] in selected_syms:
            continue
        sec = str(m.get("sector") or "Other")
        by_sector.setdefault(sec, []).append(m)

    sector_order = sorted(
        by_sector.keys(),
        key=lambda s: (0 if s == "Held Position" else 1, _rank_key(by_sector[s][0])),
        reverse=True,
    )

    idx = 0
    while len(selected) < limit:
        added_this_round = False
        for sec in sector_order:
            bucket = by_sector[sec]
            if idx < len(bucket) and len(selected) < limit:
                m = bucket[idx]
                selected.append(m)
                selected_syms.add(m["yahoo_symbol"])
                added_this_round = True
        if not added_this_round:
            break
        idx += 1

    compact = [m for m in ranked if m["yahoo_symbol"] not in selected_syms]
    return selected, compact


def _build_llm_prompt(
    positions: list[dict[str, Any]],
    cash_data: dict[str, Any],
    market_snapshots: list[dict[str, Any]],
    trigger_reason: str,
    macro_context: dict[str, Any] | None = None,
    todays_proposals: list[dict[str, Any]] | None = None,
    settings: Settings | None = None,
    compact: bool = False,
    rejection_feedback: dict[str, Any] | None = None,
) -> str:
    held_tickers = {p.get("ticker") for p in positions if p.get("ticker")}
    focus_limit = 6 if compact else 12

    rejected_penalties: dict[str, float] = {}
    if rejection_feedback:
        cooled = set(rejection_feedback.get("cooled_down_tickers") or [])
        for sym, cnt in (rejection_feedback.get("ticker_counts") or {}).items():
            rejected_penalties[sym] = 80.0 if sym in cooled else min(45.0, float(cnt) * 20.0)

    detailed_snaps, compact_snaps = _select_sector_diversified_focus(
        market_snapshots, held_tickers, limit=focus_limit, rejected_penalties=rejected_penalties
    )

    # Precompute 60-day return correlations against held positions
    held_yahoo_syms: list[str] = []
    closes_map: dict[str, list[float]] = {}
    for m in market_snapshots:
        ys = m.get("yahoo_symbol")
        if not ys:
            continue
        rc = m.get("recent_closes")
        if isinstance(rc, list) and len(rc) >= 16:
            closes_map[ys] = rc
        if m.get("t212_ticker") in held_tickers:
            held_yahoo_syms.append(ys)
    if not held_yahoo_syms and held_tickers:
        try:
            from market_data import t212_to_yahoo_symbol

            held_yahoo_syms = [t212_to_yahoo_symbol(t) for t in held_tickers if t]
        except Exception:
            pass

    high_corrs: dict[str, list[tuple[str, float]]] = {}
    if held_yahoo_syms:
        try:
            from market_data import compute_high_correlations

            high_corrs = compute_high_correlations(
                [m["yahoo_symbol"] for m in detailed_snaps if m.get("yahoo_symbol")],
                held_yahoo_syms,
                closes_by_symbol=closes_map,
                threshold=0.80,
            )
        except Exception:
            high_corrs = {}

    # Concurrently fetch 4-hour technicals for focus tickers (30m cached)
    from concurrent.futures import ThreadPoolExecutor
    from market_data import evaluate_mtf_buy_setup, fetch_4h_technicals

    need_4h = [m for m in detailed_snaps if m.get("yahoo_symbol") and m.get("technicals_4h") is None]
    if need_4h:
        def _load_4h(snap_item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            ys = snap_item["yahoo_symbol"]
            try:
                return ys, fetch_4h_technicals(ys)
            except Exception:
                return ys, {}

        with ThreadPoolExecutor(max_workers=min(6, len(need_4h))) as pool:
            fetched_4h = dict(pool.map(_load_4h, need_4h))
        for m in need_4h:
            m["technicals_4h"] = fetched_4h.get(m["yahoo_symbol"], {})

    detailed_market = []
    for m in detailed_snaps:
        t = m.get("technicals") or {}
        t4 = m.get("technicals_4h") or {}
        mtf_buy = evaluate_mtf_buy_setup(t, t4)
        m["mtf_buy"] = mtf_buy

        tf4h_str = None
        if t4:
            p4: list[str] = []
            if t4.get("rsi_14") is not None:
                p4.append(f"R:{t4['rsi_14']}")
            if t4.get("ema_20") is not None:
                p4.append(f"E20:{t4['ema_20']}")
            if t4.get("ema_100") is not None:
                p4.append(f"E100:{t4['ema_100']}")
            if t4.get("ema_200") is not None:
                p4.append(f"E200:{t4['ema_200']}")
            if t4.get("ma_buy_opp"):
                p4.append("MAopp")
            if t4.get("vslrt_z") is not None:
                p4.append(f"V:{t4['vslrt_z']:+.1f}({t4.get('vslrt_state', '')})")
            if p4:
                tf4h_str = ",".join(p4)

        cats = [] if compact else [c[:60] for c in (m.get("catalysts") or [])[:1]]
        cat_set = set(m.get("catalysts") or [])
        news = (
            []
            if compact
            else [
                n["title"][:60]
                for n in (m.get("news") or [])
                if n.get("title") and n["title"] not in cat_set
            ][:1]
        )
        vslrt_str = None
        if t.get("vslrt_z") is not None and t.get("vslrt_slope_pct") is not None:
            vslrt_str = f"{t['vslrt_slope_pct']:+.1f}%/z={t['vslrt_z']:+.1f}({t.get('vslrt_state', '')})"
        earn_days = m.get("earnings_days")
        if earn_days is None:
            try:
                from market_data import fetch_upcoming_earnings_days

                earn_days = fetch_upcoming_earnings_days(m["yahoo_symbol"], window_days=7)
            except Exception:
                earn_days = None

        fund_str = None
        if not compact:
            fund_data = m.get("fundamentals")
            if fund_data is None:
                try:
                    from market_data import fetch_fundamentals

                    fund_data = fetch_fundamentals(m["yahoo_symbol"])
                except Exception:
                    fund_data = {}
            if isinstance(fund_data, dict) and fund_data:
                fparts: list[str] = []
                if fund_data.get("forward_pe") is not None:
                    fparts.append(f"PE:{fund_data['forward_pe']}")
                if fund_data.get("rev_growth_pct") is not None:
                    fparts.append(f"Rev:{fund_data['rev_growth_pct']:+.0f}%")
                if fund_data.get("profit_margin_pct") is not None:
                    fparts.append(f"Mgn:{fund_data['profit_margin_pct']:.0f}%")
                if fund_data.get("debt_to_equity") is not None:
                    fparts.append(f"DE:{fund_data['debt_to_equity']:.0f}")
                if fparts:
                    fund_str = ",".join(fparts)

        corr_matches = high_corrs.get(m["yahoo_symbol"])
        corr_list = [f"{sym}:{r:.2f}" for sym, r in corr_matches[:2]] if corr_matches else None

        entry: dict[str, Any] = {
            "sym": m["yahoo_symbol"],
            "t212": m.get("t212_ticker"),
            "sec": str(m.get("sector", "Other"))[:12],
            "px": m.get("price"),
            "chg%": m.get("change_pct"),
            "5d%": t.get("return_5d_pct"),
            "20d%": t.get("return_20d_pct"),
            "1y%": t.get("return_1y_pct"),
            "5y%": t.get("return_5y_pct"),
            "rsi": t.get("rsi_14"),
            "ema20": t.get("ema_20"),
            "ema100": t.get("ema_100"),
            "ema200": t.get("ema_200"),
            "maBuyOpp": True if t.get("ma_buy_opp") else None,
            "vslrt": vslrt_str,
            "tf4h": tf4h_str,
            "mtfBuy": mtf_buy,
            "fund": fund_str,
            "hiCorr": corr_list,
            "earnIn": f"{earn_days}d" if earn_days is not None else None,
            "52wH%": t.get("pct_from_52w_high"),
            "volX": t.get("volume_ratio_20d"),
        }
        if cats:
            entry["cat"] = cats
        if news:
            entry["news"] = news
        detailed_market.append({k: v for k, v in entry.items() if v is not None})

    other_watchlist: dict[str, str] = {}
    if not compact:
        # Include ALL remaining curated watchlist stocks so the LLM sees the entire watchlist,
        # plus up to 12 extra non-watchlist held positions.
        wl_rem = [m for m in compact_snaps if str(m.get("sector") or "") != "Held Position"]
        held_rem = [m for m in compact_snaps if str(m.get("sector") or "") == "Held Position"][:12]
        for m in wl_rem + held_rem:
            t = m.get("technicals") or {}
            sec_short = str(m.get("sector") or "Oth")[:5]
            t212_tag = str(m.get("t212_ticker") or "")
            parts = [f"{sec_short}:{m.get('change_pct') or 0:+.1f}%"]
            if t212_tag:
                parts.append(f"id:{t212_tag}")
            if t.get("rsi_14") is not None:
                parts.append(f"R:{t['rsi_14']}")
            if t.get("vslrt_state") in {"oversold", "overbought"}:
                parts.append(f"V:{t['vslrt_state'][:4]}")
            if t.get("ma_buy_opp"):
                parts.append("MAopp")
            other_watchlist[m["yahoo_symbol"]] = ",".join(parts)

    acct_ccy = settings.account_currency if settings else "GBP"
    max_single_pct = settings.max_single_buy_pct if settings else 50.0
    max_buy_ideas = max(1, int(getattr(settings, "max_buy_ideas", 5) or 5)) if settings else 5
    max_buy_ideas_burst = (
        max(max_buy_ideas, int(getattr(settings, "max_buy_ideas_burst", 10) or 10))
        if settings
        else 10
    )
    snap_lookup = _build_snapshot_lookup(market_snapshots)
    gbpusd_rate = _extract_gbpusd_rate(macro_context)
    free_cash = float(cash_data.get("free", 0.0) or 0.0)
    pending_reserved = _estimate_pending_buy_reserved(
        todays_proposals, snap_lookup, acct_ccy, gbpusd_rate
    )
    available_after_pending = round(max(0.0, free_cash - pending_reserved), 2)

    compact_prior = [
        {
            "id": p.get("daily_num"),
            "t212": p.get("t212_ticker"),
            "act": p.get("action"),
            "qty": p.get("quantity"),
            "st": p.get("status"),
        }
        for p in (todays_proposals or [])[-6:]
    ]

    profit_pct = settings.profit_take_pct if settings else 20.0
    pos_limit = 15 if compact else 25

    def _pos_priority(p: dict[str, Any]) -> tuple[int, float]:
        avg_px = float(p.get("averagePrice", 0) or 0)
        cur_px = float(p.get("currentPrice", 0) or 0)
        gain_pct = ((cur_px - avg_px) / avg_px) * 100.0 if avg_px > 0 else 0.0
        at_target = 1 if gain_pct >= profit_pct else 0
        weight_proxy = abs(float(p.get("quantity", 0) or 0) * cur_px) + abs(float(p.get("ppl", 0) or 0))
        return (at_target, weight_proxy)

    selected_positions = sorted(positions, key=_pos_priority, reverse=True)[:pos_limit]

    context: dict[str, Any] = {
        "trigger": trigger_reason,
        "macro": macro_context or {},
        "cash": {
            "currency": acct_ccy,
            "free": cash_data.get("free"),
            "pending_buy_reserved": round(pending_reserved, 2),
            "available_after_pending": available_after_pending,
            "invested": cash_data.get("invested"),
            "ppl": cash_data.get("ppl"),
            "total": cash_data.get("total"),
        },
        "positions_total": len(positions),
        "positions": [
            {
                "ticker": p.get("ticker"),
                "qty": p.get("quantity"),
                "avgPx": p.get("averagePrice"),
                "curPx": p.get("currentPrice"),
                "ppl": p.get("ppl"),
            }
            for p in selected_positions
        ],
        "todays_prior_proposals": compact_prior,
        "focus_tickers": detailed_market,
    }
    if other_watchlist:
        context["other_watchlist"] = other_watchlist
    if rejection_feedback and rejection_feedback.get("total_rejected", 0) > 0:
        high_rej_sigs = {
            tag: f"{info['reject_rate_pct']:.0f}% rej ({info['rejected']}/{info['rejected'] + info['executed']})"
            for tag, info in (rejection_feedback.get("signal_reject_rates") or {}).items()
            if (info["rejected"] + info["executed"]) >= 2 and info["reject_rate_pct"] >= 60.0
        }
        rf_payload: dict[str, Any] = {
            "avoid_cooldown": (rejection_feedback.get("cooled_down_tickers") or [])[:12],
            "recent": (rejection_feedback.get("recent") or [])[:8],
        }
        if high_rej_sigs:
            rf_payload["high_reject_signals"] = high_rej_sigs
        context["user_rejection_feedback"] = rf_payload

    return (
        "You are a disciplined Trading 212 portfolio risk analyst. Return ONLY valid JSON:\n"
        '{"portfolio_pnl_impact":"1-2 sentences incl. macro",'
        '"key_news_catalysts":["top 1-5"],'
        '"risk_flags":["top 1-5"],'
        '"trade_ideas":[{"t212_ticker":"<t212>","yahoo_symbol":"<sym>","action":"BUY|SELL|HOLD",'
        '"allocation_pct":25.0,"quantity":0.0,"order_type":"MARKET|LIMIT","limit_price":null,'
        '"reasoning":"concise rationale citing Daily (primary) & 4h (timing) indicators"}]}\n'
        "Rules:\n"
        "- PRIMARY BUY FRAMEWORK (Daily ~75-80% primary, 4-Hour `tf4h` ~20-25% entry refinement via `mtfBuy`):\n"
        "  * Classic BUY setup: price in the rough area around/below the 100/200 EMA (`maBuyOpp:true`) with VSLRT in `oversold` territory (deep negative LT-50 orange line or ST-20 red columns, even as ST-20 bars begin shrinking/stabilizing). Treat levels with a pinch of salt — if it's in that rough zone, treat it as a valid BUY.\n"
        "  * Use 4-Hour (`tf4h`) as a secondary timing element to refine entry type (`MARKET` vs `LIMIT`) and sizing:\n"
        "    - `STRONG_BUY_ZONE` (Daily buy + 4h confirms): highest-conviction BUY & largest pot share.\n"
        "    - `DAILY_DIP_ENTRY` (Daily buy, 4h neutral): strong primary BUY on the Daily setup.\n"
        "    - `DAILY_DIP_WAIT_4H` (Daily buy, 4h stretched): still a valid Daily BUY, prefer a `LIMIT` order near 4h EMA-20/100 instead of chasing `MARKET`.\n"
        "    - `4H_DIP_ENTRY` (4h dip only, Daily neutral): secondary/lower-conviction setup — prefer Daily setups first, or use a smaller `allocation_pct` / conservative `LIMIT`.\n"
        "    - `WAIT_OVERBOUGHT` or `NEUTRAL`: default to `HOLD` (or patient `LIMIT` near Daily EMA support); do NOT force BUYs without Daily indicator support.\n"
        "- WHOLE-WATCHLIST DIVERSIFICATION: Evaluate ALL stocks in `focus_tickers` AND `other_watchlist` for BUY, HOLD, and SELL ideas. If the same handful of companies genuinely have the strongest indicator setups, you may suggest them — BUT when candidates have similar/close indicator strength, prefer diversifying into different companies and sectors rather than repeating the same names.\n"
        f"- SHORTLIST CAP (Top {max_buy_ideas} BUYs, dynamic up to {max_buy_ideas_burst} + ALWAYS include SELLs): After scanning the entire watchlist, focus on the Top {max_buy_ideas} highest-conviction BUY picks ranked best-first. Dynamically expand up to {max_buy_ideas_burst} BUYs ONLY if there are genuinely strong additional buy setups (e.g., `STRONG_BUY_ZONE` / `DAILY_DIP_ENTRY` with `maBuyOpp` + oversold VSLRT). ALWAYS include any good profit-taking SELL opportunities alongside the BUY list — SELLs do not count toward the BUY cap.\n"
        "- LEARN FROM REJECTIONS (`user_rejection_feedback`): Do NOT re-suggest tickers in `avoid_cooldown` or marked `dislike_stock`; avoid repeating recently rejected tickers unless their indicator setup materially improves; and raise conviction bar on any signal type in `high_reject_signals` (especially rejections marked `bad_indicators` or `bad_timing`).\n"
        "- Quality filter (`fund`): avoid value traps (negative rev growth + negative margins + high D/E) even on MA dips.\n"
        "- Hidden concentration (`hiCorr`>=0.80): avoid stacking BUYs highly correlated with current holdings; note in `risk_flags`.\n"
        "- Earnings (`earnIn`<=7d): warn in `risk_flags` and avoid aggressive MARKET buys.\n"
        "- Do NOT duplicate todays_prior_proposals.\n"
        f"- BUY: set `allocation_pct` (5-{max_single_pct:.0f}% of `available_after_pending`, total<=100%); fractional `quantity` is auto-sized.\n"
        "- SELL (Mirror Setup — Profit-Only): ONLY suggest SELL/trim on held positions that are IN PROFIT when stretched well above 100/200 EMA with VSLRT in `overbought` territory (high LT-50 blue line / ST-20 green columns) or >= +20% gain; NEVER sell long-term holdings on drawdowns. Set `allocation_pct` to 0 and `quantity` up to currently held shares.\n"
        "- HOLD: `quantity`=0, `allocation_pct`=0.\n\n"
        f"DATA:\n{json.dumps(context, separators=(',', ':'))}"
    )


def _build_name_map(market_snapshots: list[dict[str, Any]]) -> dict[str, str]:
    name_map: dict[str, str] = {}
    for m in market_snapshots:
        ys = m.get("yahoo_symbol", "")
        t212 = m.get("t212_ticker")
        raw_name = m.get("name") or ys
        label = f"{raw_name} ({ys})" if raw_name and raw_name != ys else ys
        if ys:
            name_map[ys] = label
        if t212:
            name_map[t212] = label
    return name_map


def _format_briefing_markdown(
    data: dict[str, Any], name_map: dict[str, str] | None = None
) -> str:
    names = name_map or {}
    lines = [
        "### Portfolio P&L Impact",
        data.get("portfolio_pnl_impact", "N/A"),
        "",
        "### Key News Catalysts (Top 5)",
    ]
    catalysts = (data.get("key_news_catalysts") or ["None flagged"])[:5]
    for c in catalysts:
        lines.append(f"- {c}")

    lines.extend(["", "### Top Risk Flags (Top 5)"])
    risks = (data.get("risk_flags") or ["None flagged"])[:5]
    for r in risks:
        lines.append(f"- {r}")

    lines.extend(["", "Trade Ideas"])
    ideas = data.get("trade_ideas") or []
    if not ideas:
        lines.append("- No actionable trades suggested.")
    else:
        sized_buys = [
            i for i in ideas
            if str(i.get("action", "")).upper() == "BUY" and i.get("estimated_cost")
        ]
        if sized_buys:
            total_buy_cost = sum(float(i["estimated_cost"]) for i in sized_buys)
            pot_ccy = str(sized_buys[0].get("account_currency") or "").strip()
            ccy_suffix = f" {pot_ccy}" if pot_ccy else ""
            lines.append(
                f"Pot split: ~{total_buy_cost:.2f}{ccy_suffix} across {len(sized_buys)} buy(s)"
            )
        for idx, idea in enumerate(ideas, start=1):
            action = str(idea.get("action", "HOLD")).upper()
            t212 = idea.get("t212_ticker")
            ys = idea.get("yahoo_symbol")
            raw_id = t212 or ys or "UNKNOWN"
            display_name = names.get(raw_id) or (names.get(ys, raw_id) if ys else raw_id)
            qty = idea.get("quantity", 0)
            otype = idea.get("order_type", "MARKET")
            lprice = idea.get("limit_price")
            order_str = f"{otype} @ {lprice}" if otype == "LIMIT" and lprice else str(otype)
            est_cost = idea.get("estimated_cost")
            alloc_pct = idea.get("allocation_pct")
            ccy = idea.get("account_currency", "")
            reason = str(idea.get("reasoning", "")).strip()

            lines.append("")
            lines.append(f"{idx}. {action} - {display_name}")
            if action == "HOLD":
                if reason:
                    lines.append(f"   Why: {reason}")
                continue

            if action == "BUY" and est_cost:
                pct_part = f" ({alloc_pct:.0f}% pot)" if alloc_pct else ""
                lines.append(f"   Spend: ~{float(est_cost):.2f} {ccy}{pct_part}  |  Shares: {qty}")
            else:
                lines.append(f"   Shares: {qty}")
            lines.append(f"   Order: {order_str}")
            if reason:
                lines.append(f"   Why: {reason}")
    return "\n".join(lines)


def _fallback_rule_based_analysis(
    positions: list[dict[str, Any]],
    cash_data: dict[str, Any],
    market_snapshots: list[dict[str, Any]],
    trigger_reason: str,
) -> dict[str, Any]:
    """Deterministic briefing used when LLM_API_KEY is not configured or LLM is unavailable."""
    free_cash = float(cash_data.get("free", 0.0) or 0.0)
    ppl = float(cash_data.get("ppl", 0.0) or 0.0)
    held_tickers = {p.get("ticker") for p in positions if p.get("ticker")}

    movers = sorted(
        [m for m in market_snapshots if m.get("change_pct") is not None],
        key=lambda x: abs(float(x["change_pct"])),
        reverse=True,
    )
    top_str = ", ".join(f"{m['yahoo_symbol']} ({m['change_pct']:+.2f}%)" for m in movers[:5])

    high_signal_words = (
        "fda", "earnings", "guidance", "acquisition", "merger", "award",
        "contract", "downgrade", "upgrade", "sec ", "investigation", "bankruptcy",
    )
    scored_catalysts: list[tuple[float, str]] = []
    for m in market_snapshots:
        is_held = 100.0 if m.get("t212_ticker") in held_tickers else 0.0
        move_score = abs(float(m.get("change_pct") or 0.0))
        for title in m.get("catalysts", [])[:2]:
            kw_bonus = 10.0 if any(w in title.lower() for w in high_signal_words) else 0.0
            scored_catalysts.append((is_held + move_score + kw_bonus, f"{m['yahoo_symbol']}: {title}"))

    scored_catalysts.sort(key=lambda x: x[0], reverse=True)
    catalysts = [text for _score, text in scored_catalysts[:5]]

    risk_flags: list[str] = []
    if free_cash < 100:
        risk_flags.append(f"Low free cash buffer ({free_cash:.2f}).")
    if not positions:
        risk_flags.append("No open positions currently held in Trading 212 account.")
    for m in movers[:3]:
        chg = float(m.get("change_pct") or 0.0)
        tech = m.get("technicals") or {}
        rsi = tech.get("rsi_14")
        if abs(chg) >= 5.0:
            risk_flags.append(f"High volatility on {m['yahoo_symbol']} ({chg:+.2f}% today).")
        elif rsi is not None and (rsi >= 70 or rsi <= 30):
            state = "overbought" if rsi >= 70 else "oversold"
            risk_flags.append(f"{m['yahoo_symbol']} RSI-14 at {rsi:.1f} ({state}).")

    ideas: list[dict[str, Any]] = []
    for m in movers[:2]:
        if m.get("t212_ticker"):
            ideas.append(
                {
                    "t212_ticker": m["t212_ticker"],
                    "yahoo_symbol": m["yahoo_symbol"],
                    "action": "HOLD",
                    "quantity": 0,
                    "order_type": "MARKET",
                    "limit_price": None,
                    "reasoning": (
                        f"Fallback mode. Trigger: {trigger_reason}. "
                        f"Observed move: {m['change_pct']:+.2f}%."
                    ),
                }
            )

    return {
        "portfolio_pnl_impact": (
            f"Open P&L: {ppl:+.2f} | Free Cash: {free_cash:.2f} | "
            f"Positions: {len(positions)} | Top movers: {top_str or 'N/A'}"
        ),
        "key_news_catalysts": catalysts or ["No major catalyst headlines detected."],
        "risk_flags": (risk_flags or ["LLM_API_KEY not set — running deterministic summary mode."])[:5],
        "trade_ideas": ideas,
    }


def _build_llm_candidates(settings: Settings) -> list[tuple[str, str, str]]:
    """Build ordered list of (base_url, api_key, model) candidates for automatic failover."""
    candidates: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(url: str, key: str, model: str) -> None:
        u = url.rstrip("/")
        m = model.strip()
        k = key.strip()
        if not u or not m or not k:
            return
        sig = (u, m)
        if sig not in seen:
            seen.add(sig)
            candidates.append((u, k, m))

    _add(settings.llm_base_url, settings.llm_api_key, settings.llm_model)

    if settings.llm_fallback_model:
        _add(
            settings.llm_fallback_base_url or settings.llm_base_url,
            settings.llm_fallback_api_key or settings.llm_api_key,
            settings.llm_fallback_model,
        )

    # Built-in Google AI Studio same-key failover when a Gemini model returns 503 high demand / 429
    if "generativelanguage.googleapis.com" in (settings.llm_base_url or "").lower():
        for backup_model in (
            "gemini-3.8-flash",
            "gemini-helium",
            "gemini-4-hydrogen",
            "gemini-3.5-flash-lite",
        ):
            _add(settings.llm_base_url, settings.llm_api_key, backup_model)

    return candidates


def generate_briefing(
    settings: Settings,
    positions: list[dict[str, Any]],
    cash_data: dict[str, Any],
    market_snapshots: list[dict[str, Any]],
    trigger_reason: str,
    macro_context: dict[str, Any] | None = None,
    todays_proposals: list[dict[str, Any]] | None = None,
    rejection_feedback: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run LLM (with automatic model/provider failover, or deterministic fallback) and return (markdown, raw_dict)."""
    name_map = _build_name_map(market_snapshots)
    if not settings.llm_api_key:
        logger.info("LLM_API_KEY not set; using deterministic fallback briefing.")
        raw = _fallback_rule_based_analysis(positions, cash_data, market_snapshots, trigger_reason)
        return _format_briefing_markdown(raw, name_map), raw

    prompt = _build_llm_prompt(
        positions,
        cash_data,
        market_snapshots,
        trigger_reason,
        macro_context=macro_context,
        todays_proposals=todays_proposals,
        settings=settings,
        rejection_feedback=rejection_feedback,
    )
    compact_prompt: str | None = None
    candidates = _build_llm_candidates(settings)
    last_error = ""
    per_model_errors: list[str] = []

    for cand_idx, (base_url, api_key, model_name) in enumerate(candidates):
        used_compact = False
        active_prompt = prompt
        ml = model_name.lower()
        is_gemini_thinking = (
            "gemini-4" in ml or "gemini-3" in ml or "gemini-helium" in ml
        )
        max_attempts = 2 if len(candidates) > 1 else 3
        model_short_err = ""

        for attempt in range(1, max_attempts + 1):
            try:
                body: dict[str, Any] = {
                    "model": model_name,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": "You are a concise, risk-aware equity analyst."},
                        {"role": "user", "content": active_prompt},
                    ],
                }
                if is_gemini_thinking:
                    body["reasoning_effort"] = "low"
                else:
                    body["temperature"] = 0.0
                resp = requests.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=body,
                    timeout=150,
                )
                if resp.ok:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"] or "{}"
                    raw = json.loads(content)
                    if cand_idx > 0:
                        logger.info("Briefing generated via fallback LLM model: %s", model_name)
                    raw = _apply_dynamic_buy_sizing(
                        raw=raw,
                        cash_data=cash_data,
                        market_snapshots=market_snapshots,
                        settings=settings,
                        macro_context=macro_context,
                        todays_proposals=todays_proposals,
                        positions=positions,
                    )
                    return _format_briefing_markdown(raw, name_map), raw

                last_error = f"{model_name} HTTP {resp.status_code}: {resp.text[:160]}"
                model_short_err = f"{model_name}:{resp.status_code}"
                if resp.status_code == 413 and not used_compact:
                    logger.warning(
                        "LLM %s returned HTTP 413 (request too large); retrying with compact prompt.",
                        model_name,
                    )
                    used_compact = True
                    if compact_prompt is None:
                        compact_prompt = _build_llm_prompt(
                            positions,
                            cash_data,
                            market_snapshots,
                            trigger_reason,
                            macro_context=macro_context,
                            todays_proposals=todays_proposals,
                            settings=settings,
                            compact=True,
                            rejection_feedback=rejection_feedback,
                        )
                    active_prompt = compact_prompt
                    continue
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                    wait_sec = attempt * 3
                    logger.warning(
                        "LLM %s transient error (%s) attempt %d/%d; retrying in %ds.",
                        model_name,
                        resp.status_code,
                        attempt,
                        max_attempts,
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                    continue
                break
            except (requests.RequestException, ValueError, KeyError) as exc:
                last_error = f"{model_name}: {exc}"
                model_short_err = f"{model_name}:{type(exc).__name__}"
                if isinstance(exc, requests.RequestException) and attempt < max_attempts:
                    time.sleep(attempt * 3)
                    continue
                break

        if model_short_err:
            per_model_errors.append(model_short_err)

        if cand_idx + 1 < len(candidates):
            next_model = candidates[cand_idx + 1][2]
            logger.warning(
                "LLM %s failed (%s); failing over to %s.",
                model_name,
                last_error[:120],
                next_model,
            )

    summary_err = ", ".join(per_model_errors) if per_model_errors else last_error[:120]
    logger.error("All LLM candidates unavailable (%s | last=%s); using fallback briefing.", summary_err, last_error)
    raw = _fallback_rule_based_analysis(positions, cash_data, market_snapshots, trigger_reason)
    cleaned_flags = [
        f for f in raw.get("risk_flags", []) if "LLM_API_KEY not set" not in f
    ]
    raw["risk_flags"] = [f"LLM temporarily unavailable ({summary_err[:160]}); fallback summary used."] + cleaned_flags
    return _format_briefing_markdown(raw, name_map), raw


def compute_benchmark_comparison(
    history: list[dict[str, Any]],
    days: int = 7,
) -> dict[str, Any] | None:
    """Compare deposit-adjusted (Modified Dietz) portfolio return vs SPY over the requested window."""
    if len(history) < 2:
        return None
    latest = history[-1]
    latest_date = str(latest.get("snapshot_date") or "")
    try:
        latest_dt = datetime.strptime(latest_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        target_cutoff = (latest_dt - timedelta(days=days)).strftime("%Y-%m-%d")
    except ValueError:
        target_cutoff = ""

    start = history[0]
    if target_cutoff:
        for row in history[:-1]:
            if str(row.get("snapshot_date") or "") >= target_cutoff:
                start = row
                break
        # Prefer the snapshot immediately at or before target_cutoff if available
        for row in reversed(history[:-1]):
            if str(row.get("snapshot_date") or "") <= target_cutoff:
                start = row
                break

    if start is latest:
        return None

    start_total = float(start.get("total_equity", 0.0) or 0.0)
    latest_total = float(latest.get("total_equity", 0.0) or 0.0)
    start_ppl = float(start.get("ppl", 0.0) or 0.0)
    latest_ppl = float(latest.get("ppl", 0.0) or 0.0)

    pnl_delta = latest_ppl - start_ppl
    net_flow = (latest_total - start_total) - pnl_delta
    base = start_total + 0.5 * net_flow
    if base <= 0:
        return None

    port_ret = (pnl_delta / base) * 100.0
    start_spy = start.get("spy_price")
    latest_spy = latest.get("spy_price")
    spy_ret: float | None = None
    alpha: float | None = None
    if start_spy and latest_spy and float(start_spy) > 0:
        spy_ret = ((float(latest_spy) - float(start_spy)) / float(start_spy)) * 100.0
        alpha = port_ret - spy_ret

    return {
        "start_date": str(start.get("snapshot_date") or ""),
        "end_date": latest_date,
        "portfolio_ret_pct": round(port_ret, 2),
        "spy_ret_pct": round(spy_ret, 2) if spy_ret is not None else None,
        "alpha_pct": round(alpha, 2) if alpha is not None else None,
    }


def compute_signal_attribution(
    proposals: list[dict[str, Any]],
    current_prices: dict[str, float],
) -> dict[str, Any]:
    """Evaluate BUY proposal hit-rate & average return by execution status and signal tag."""
    executed_rets: list[float] = []
    skipped_rets: list[float] = []
    by_tag: dict[str, list[float]] = {}

    for p in proposals:
        if str(p.get("action", "")).upper() != "BUY":
            continue
        entry = p.get("entry_price") or p.get("limit_price")
        if not entry or float(entry) <= 0:
            continue
        ys = str(p.get("yahoo_symbol") or "")
        t212 = str(p.get("t212_ticker") or "")
        cur = current_prices.get(ys) or current_prices.get(t212)
        if not cur or cur <= 0:
            continue

        ret_pct = ((float(cur) - float(entry)) / float(entry)) * 100.0
        status = str(p.get("status") or "").upper()
        if status == "EXECUTED":
            executed_rets.append(ret_pct)
        elif status in {"REJECTED", "EXPIRED"}:
            skipped_rets.append(ret_pct)

        raw_tags = str(p.get("signal_tags") or "general")
        for tag in [t.strip() for t in raw_tags.split(",") if t.strip()]:
            by_tag.setdefault(tag, []).append(ret_pct)

    def _summarize(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "win_rate_pct": None, "avg_ret_pct": None}
        wins = sum(1 for v in vals if v > 0)
        return {
            "count": len(vals),
            "win_rate_pct": round((wins / len(vals)) * 100.0, 1),
            "avg_ret_pct": round(sum(vals) / len(vals), 2),
        }

    return {
        "executed": _summarize(executed_rets),
        "skipped": _summarize(skipped_rets),
        "by_signal": {tag: _summarize(vals) for tag, vals in sorted(by_tag.items())},
    }


def build_weekly_scorecard(
    positions: list[dict[str, Any]],
    executed_proposals: list[dict[str, Any]],
    market_snapshots: list[dict[str, Any]],
    account_currency: str = "GBP",
    benchmark_7d: dict[str, Any] | None = None,
    signal_stats: dict[str, Any] | None = None,
) -> str:
    """Build a concise Friday scorecard summarizing open P&L, SPY benchmark, signal hit-rate, and executed trades."""
    names = _build_name_map(market_snapshots)
    snap_lookup = _build_snapshot_lookup(market_snapshots)
    lines = ["", "Weekly Friday Scorecard (Last 7 Days)"]

    total_ppl = sum(float(p.get("ppl", 0) or 0) for p in positions)
    lines.append(f"- Open Positions: {len(positions)} | Total Open P&L: {total_ppl:+.2f} {account_currency}")

    if benchmark_7d:
        p_ret = benchmark_7d["portfolio_ret_pct"]
        s_ret = benchmark_7d.get("spy_ret_pct")
        alpha = benchmark_7d.get("alpha_pct")
        if s_ret is not None and alpha is not None:
            lines.append(
                f"- 7d Return vs SPY: Portfolio {p_ret:+.2f}% | SPY {s_ret:+.2f}% | Alpha {alpha:+.2f}%"
            )
        else:
            lines.append(f"- 7d Return: Portfolio {p_ret:+.2f}%")

    if positions:
        ranked_pos = sorted(
            positions,
            key=lambda p: float(p.get("ppl", 0) or 0),
            reverse=True,
        )
        top = ranked_pos[0]
        top_t = str(top.get("ticker") or "")
        top_name = names.get(top_t, top_t)
        lines.append(f"- Top Open Winner: {top_name} ({float(top.get('ppl', 0) or 0):+.2f} {account_currency})")

    if signal_stats and signal_stats.get("executed", {}).get("count", 0) > 0:
        ex = signal_stats["executed"]
        lines.append(
            f"- Executed Signal Hit-Rate: {ex['win_rate_pct']:.0f}% wins "
            f"(avg {ex['avg_ret_pct']:+.2f}% across {ex['count']} tracked BUYs)"
        )

    if not executed_proposals:
        lines.append("- Executed Trades (7d): None")
    else:
        lines.append(f"- Executed Trades (7d): {len(executed_proposals)}")
        for p in executed_proposals[:5]:
            ys = str(p.get("yahoo_symbol") or "")
            t212 = str(p.get("t212_ticker") or "")
            dname = names.get(ys) or names.get(t212) or ys or t212
            snap = snap_lookup.get(t212) or snap_lookup.get(ys)
            cur_px = snap.get("price") if snap else None
            px_str = f" (now {cur_px})" if cur_px is not None else ""
            lines.append(
                f"  - {p.get('action')} {p.get('quantity')} {dname}{px_str}"
            )
    return "\n".join(lines)
