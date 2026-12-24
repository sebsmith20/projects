"""Telegram Human-in-the-Loop Bot for approving/rejecting trade proposals from your phone.

Security: ONLY responds to messages from the configured TELEGRAM_CHAT_ID.
Uses pure-Python `requests` long-polling (no extra dependencies or native DLLs).
"""

from __future__ import annotations

import json
import logging
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from analyst import (
    _build_llm_candidates,
    _convert_to_account_currency,
    _infer_quote_currency,
    compute_benchmark_comparison,
    compute_signal_attribution,
)
from config import Settings, configure_logging, load_settings
from executor import approve_and_execute
from market_data import (
    _fetch_chart_http,
    _fetch_chart_raw,
    compute_return_correlation,
    evaluate_mtf_buy_setup,
    fetch_4h_technicals,
    fetch_fundamentals,
    fetch_symbol_snapshot,
    fetch_upcoming_earnings_days,
    get_cached_closes,
    t212_to_yahoo_symbol,
)
from monitor import run_cycle
from notifier import build_telegram_inline_keyboard, load_watchlist_name_map
from storage import Storage
from t212_client import Trading212Client

logger = logging.getLogger(__name__)
_SHUTDOWN = False


def _handle_signal(signum: int, _frame: object) -> None:
    global _SHUTDOWN
    logger.info("Received signal %s; stopping Telegram bot.", signum)
    _SHUTDOWN = True


_REJECT_REASON_LABELS: dict[str, str] = {
    "bad_indicators": "Indicators off",
    "dislike_stock": "Don't want stock (cooldown)",
    "bad_timing": "Bad timing",
    "high_risk": "Too risky / size",
}


def _build_reject_reason_keyboard(proposal_id: int) -> dict[str, Any]:
    """One-tap follow-up buttons so the user can teach the bot why a proposal was rejected."""
    return {
        "inline_keyboard": [
            [
                {"text": "Indicators off", "callback_data": f"rreason:{proposal_id}:bad_indicators"},
                {"text": "Don't want stock", "callback_data": f"rreason:{proposal_id}:dislike_stock"},
            ],
            [
                {"text": "Bad timing", "callback_data": f"rreason:{proposal_id}:bad_timing"},
                {"text": "Too risky / size", "callback_data": f"rreason:{proposal_id}:high_risk"},
            ],
        ]
    }


class TelegramBot:
    def __init__(
        self,
        bot_token: str,
        allowed_chat_id: str,
        storage: Storage,
        client: Trading212Client,
        env: str,
        watchlist_path: Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        if not bot_token or not allowed_chat_id:
            raise ValueError("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set in .env.")
        self.base_url = f"https://api.telegram.org/bot{bot_token}"
        self.allowed_chat_id = str(allowed_chat_id).strip()
        self.storage = storage
        self.client = client
        self.env = env
        self.watchlist_path = watchlist_path
        self.settings = settings
        self._offset: int | None = None

    def _display_name(self, prop: dict[str, Any], names: dict[str, str]) -> str:
        ys = str(prop.get("yahoo_symbol") or "")
        t212 = str(prop.get("t212_ticker") or "")
        return names.get(ys) or names.get(t212) or ys or t212

    def send_text(self, text: str, reply_markup: dict[str, object] | None = None) -> None:
        try:
            payload: dict[str, object] = {"chat_id": self.allowed_chat_id, "text": text[:4000]}
            if reply_markup:
                payload["reply_markup"] = reply_markup
            resp = requests.post(
                f"{self.base_url}/sendMessage",
                json=payload,
                timeout=15,
            )
            if not resp.ok:
                logger.warning("Telegram sendMessage failed (%s): %s", resp.status_code, resp.text[:200])
        except Exception as exc:
            logger.warning("Telegram sendMessage error: %s", exc)

    def _load_watchlist_meta(self) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
        active_settings = self.settings or load_settings()
        path = self.watchlist_path or active_settings.watchlist_path
        if not path or not path.exists():
            return {}, []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            by_key: dict[str, dict[str, str]] = {}
            entries: list[dict[str, str]] = []
            for item in data.get("tickers", []):
                ys = str(item.get("yahoo_symbol") or "").strip()
                t212 = str(item.get("t212_ticker") or "").strip()
                raw_name = str(item.get("name") or "").strip()
                sector = str(item.get("sector") or "Other").strip()
                entry = {
                    "yahoo_symbol": ys,
                    "t212_ticker": t212,
                    "name": raw_name or ys or t212,
                    "sector": sector,
                }
                entries.append(entry)
                if ys:
                    by_key[ys.upper()] = entry
                if t212:
                    by_key[t212.upper()] = entry
            return by_key, entries
        except Exception:
            return {}, []

    def _format_portfolio_report(
        self,
        cash: dict[str, Any],
        positions: list[dict[str, Any]],
        settings: Settings,
        gbpusd_rate: float | None = None,
        high_corr_pairs: list[tuple[str, str, float]] | None = None,
        benchmark_7d: dict[str, Any] | None = None,
    ) -> str:
        ccy = settings.account_currency
        free = float(cash.get("free", 0.0) or 0.0)
        invested = float(cash.get("invested", 0.0) or 0.0)
        ppl_total = float(cash.get("ppl", 0.0) or 0.0)
        total = float(cash.get("total") or (free + invested) or 0.0)

        meta_map, _ = self._load_watchlist_meta()
        lines = [
            f"Portfolio Deep-Dive ({self.env.upper()})",
            f"Total: {total:.2f} {ccy} | Invested: {invested:.2f} | Free: {free:.2f}",
            f"Open P&L: {ppl_total:+.2f} {ccy} | Profit Target: +{settings.profit_take_pct:.0f}% | Max Weight: {settings.max_position_weight_pct:.0f}%",
        ]
        if benchmark_7d:
            s7 = (
                f" | SPY {benchmark_7d['spy_ret_pct']:+.2f}% (Alpha {benchmark_7d['alpha_pct']:+.2f}%)"
                if benchmark_7d.get("spy_ret_pct") is not None
                else ""
            )
            lines.append(f"7d Return: {benchmark_7d['portfolio_ret_pct']:+.2f}%{s7}")

        if not positions:
            lines.append("\nNo open positions.")
            return "\n".join(lines)

        rows: list[dict[str, Any]] = []
        for p in positions:
            ticker = str(p.get("ticker") or "")
            qty = float(p.get("quantity", 0.0) or 0.0)
            avg_px = float(p.get("averagePrice", 0.0) or 0.0)
            cur_px = float(p.get("currentPrice", 0.0) or 0.0)
            ppl = float(p.get("ppl", 0.0) or 0.0)
            gain_pct = ((cur_px - avg_px) / avg_px) * 100.0 if avg_px > 0 else 0.0

            ys = t212_to_yahoo_symbol(ticker) if ticker else ""
            meta = meta_map.get(ticker.upper()) or meta_map.get(ys.upper()) or {}
            name = meta.get("name") or ys or ticker
            sector = meta.get("sector") or "Other"
            label = f"{name} ({ys})" if ys and name != ys else (name or ticker)

            quote_ccy = _infer_quote_currency(None, ticker, ys)
            cur_acct = _convert_to_account_currency(cur_px, quote_ccy, ccy, gbpusd_rate)
            est_val = qty * cur_acct
            weight_pct = (est_val / total) * 100.0 if total > 0 else 0.0

            rows.append(
                {
                    "label": label,
                    "sector": sector,
                    "qty": qty,
                    "avg_px": avg_px,
                    "cur_px": cur_px,
                    "ppl": ppl,
                    "gain_pct": gain_pct,
                    "est_val": est_val,
                    "weight_pct": weight_pct,
                }
            )

        rows.sort(key=lambda r: (-r["weight_pct"], -r["ppl"]))
        sector_weights: dict[str, float] = {}
        for r in rows:
            sector_weights[r["sector"]] = sector_weights.get(r["sector"], 0.0) + r["weight_pct"]

        lines.append("\nHoldings (by weight):")
        for r in rows:
            cap_flag = " [>CAP]" if settings.max_position_weight_pct > 0 and r["weight_pct"] > settings.max_position_weight_pct else ""
            if r["gain_pct"] >= settings.profit_take_pct:
                target_note = f"Profit target HIT (>= +{settings.profit_take_pct:.0f}%)"
            elif r["gain_pct"] > 0:
                to_go = settings.profit_take_pct - r["gain_pct"]
                target_note = f"+{to_go:.1f}% to +{settings.profit_take_pct:.0f}% target"
            else:
                target_note = "Long-term hold (no drawdown sell)"

            lines.append(
                f"\n- {r['label']} [{r['sector']}]\n"
                f"  Weight: {r['weight_pct']:.1f}%{cap_flag} (~{r['est_val']:.2f} {ccy}) | Qty: {r['qty']:g}\n"
                f"  P&L: {r['ppl']:+.2f} {ccy} ({r['gain_pct']:+.1f}%) | {target_note}"
            )

        lines.append("\nSector Breakdown:")
        for sec, wt in sorted(sector_weights.items(), key=lambda kv: -kv[1]):
            lines.append(f"- {sec}: {wt:.1f}%")
        if total > 0:
            cash_pct = (free / total) * 100.0
            lines.append(f"- Cash: {cash_pct:.1f}%")

        if high_corr_pairs:
            lines.append("\nHigh Correlation Overlap (>=0.80):")
            for sym_a, sym_b, corr in high_corr_pairs[:5]:
                lines.append(f"- {sym_a} <-> {sym_b}: {corr:.2f} (move together)")

        return "\n".join(lines)

    def _format_ticker_card(
        self,
        snap: dict[str, Any],
        earnings_days: int | None,
        fundamentals: dict[str, Any] | None = None,
        tech_4h: dict[str, Any] | None = None,
    ) -> str:
        ys = str(snap.get("yahoo_symbol") or "")
        name = str(snap.get("name") or ys)
        sector = str(snap.get("sector") or "Other")
        header = f"{name} ({ys})" if name and name != ys else ys
        price = snap.get("price")
        ccy = snap.get("currency") or ""
        chg = snap.get("change_pct")
        t = snap.get("technicals") or {}
        t4 = tech_4h if tech_4h is not None else (snap.get("technicals_4h") or {})

        if price is None:
            return f"Could not fetch market data for '{ys}'. Check the symbol (e.g. NVDA, BARC.L, SPY)."

        chg_str = f" ({chg:+.2f}% today)" if chg is not None else ""
        lines = [
            f"{header} — {sector}",
            f"Price: {price} {ccy}".strip() + chg_str,
        ]

        ret_parts = []
        for label, key in [("5d", "return_5d_pct"), ("20d", "return_20d_pct"), ("1y", "return_1y_pct"), ("5y", "return_5y_pct")]:
            val = t.get(key)
            if val is not None:
                ret_parts.append(f"{label} {val:+.1f}%")
        if ret_parts:
            lines.append("Returns: " + " | ".join(ret_parts))

        ema_parts = []
        for label, key in [("20d", "ema_20"), ("100d", "ema_100"), ("200d", "ema_200")]:
            val = t.get(key)
            if val is not None:
                ema_parts.append(f"{label} {val}")
        if ema_parts:
            lines.append("Daily EMAs: " + " | ".join(ema_parts))

        ma_opp = bool(t.get("ma_buy_opp"))
        lines.append(
            "Daily MA Signal: BUYING OPPORTUNITY (touching/below 100/200d MA)"
            if ma_opp
            else "Daily MA Signal: Above 100/200d MA"
        )

        stat_parts = []
        if t.get("rsi_14") is not None:
            stat_parts.append(f"Daily RSI-14: {t['rsi_14']}")
        if t.get("volume_ratio_20d") is not None:
            stat_parts.append(f"Vol: {t['volume_ratio_20d']}x")
        if t.get("pct_from_52w_high") is not None:
            stat_parts.append(f"52w High: {t['pct_from_52w_high']:+.1f}%")
        if stat_parts:
            lines.append(" | ".join(stat_parts))

        vslrt_state = t.get("vslrt_state")
        if t.get("vslrt_z") is not None and t.get("vslrt_slope_pct") is not None:
            st_val = t.get("vslrt_st_val")
            lt_val = t.get("vslrt_lt_val")
            st_str = t.get("vslrt_st_strength")
            extra = ""
            if st_val is not None:
                lt_part = f", LT(50) {lt_val:+.2f}" if lt_val is not None else ""
                vol_part = f", vol {st_str:+d}" if st_str is not None else ""
                extra = f" | ST(20) {st_val:+.2f}{lt_part}{vol_part}"
            lines.append(
                f"Daily VSLRT: {t['vslrt_slope_pct']:+.2f}% | z={t['vslrt_z']:+.2f} ({vslrt_state or 'neutral'}){extra}"
            )

        if t4:
            p4_parts: list[str] = []
            if t4.get("rsi_14") is not None:
                p4_parts.append(f"RSI-14 {t4['rsi_14']}")
            e4 = []
            for lbl, key in [("20", "ema_20"), ("100", "ema_100"), ("200", "ema_200")]:
                if t4.get(key) is not None:
                    e4.append(f"{lbl}:{t4[key]}")
            if e4:
                p4_parts.append("EMAs " + "/".join(e4))
            if t4.get("vslrt_z") is not None:
                p4_parts.append(f"VSLRT z={t4['vslrt_z']:+.2f} ({t4.get('vslrt_state') or 'neutral'})")
            if t4.get("ma_buy_opp"):
                p4_parts.append("4H MA Opp")
            if p4_parts:
                lines.append("4H Timeframe: " + " | ".join(p4_parts))

        fund = fundamentals or {}
        if fund:
            f_parts = []
            if fund.get("forward_pe") is not None:
                f_parts.append(f"Fwd P/E {fund['forward_pe']}")
            if fund.get("rev_growth_pct") is not None:
                f_parts.append(f"Rev {fund['rev_growth_pct']:+.1f}%")
            if fund.get("profit_margin_pct") is not None:
                f_parts.append(f"Margin {fund['profit_margin_pct']:.1f}%")
            if fund.get("debt_to_equity") is not None:
                f_parts.append(f"D/E {fund['debt_to_equity']:.0f}")
            if fund.get("dividend_yield_pct") is not None:
                f_parts.append(f"Div {fund['dividend_yield_pct']:.2f}%")
            if f_parts:
                lines.append("Fundamentals: " + " | ".join(f_parts))

        if earnings_days is not None:
            warn = " [EARNINGS RISK]" if earnings_days <= 7 else ""
            lines.append(f"Next Earnings: in {earnings_days} day(s){warn}")
        else:
            lines.append("Next Earnings: None within 30d")

        # Multi-timeframe verdict (Daily primary + 4h timing refinement)
        mtf = evaluate_mtf_buy_setup(t, t4)
        verdict_map = {
            "STRONG_BUY_ZONE": "Strong Buy Zone (Daily dip confirmed by 4h)",
            "DAILY_DIP_ENTRY": "Buy Opportunity (Daily support; 4h neutral)",
            "DAILY_DIP_WAIT_4H": "Daily Buy Opportunity — 4h stretched (use LIMIT near 4h EMA)",
            "4H_DIP_ENTRY": "Secondary 4h Dip Only (Daily neutral — smaller size or wait)",
            "WAIT_OVERBOUGHT": "Extended / Overbought — wait for pullback or consider trim if in profit",
            "NEUTRAL": "Neutral / Hold",
        }
        verdict = verdict_map.get(mtf, "Neutral / Hold")
        lines.append(f"\nVerdict (Daily primary + 4h): {verdict}")

        news = snap.get("news") or []
        if news:
            lines.append("\nLatest Headlines:")
            for item in news[:2]:
                title = str(item.get("title") or "").strip()
                if title:
                    lines.append(f"- {title[:110]}")

        return "\n".join(lines)

    def _compute_held_correlations(
        self,
        positions: list[dict[str, Any]],
        threshold: float = 0.80,
    ) -> list[tuple[str, str, float]]:
        syms = list(
            dict.fromkeys(
                t212_to_yahoo_symbol(str(p.get("ticker") or ""))
                for p in positions
                if p.get("ticker")
            )
        )[:12]
        if len(syms) < 2:
            return []
        closes_map: dict[str, list[float]] = {}
        for s in syms:
            c = get_cached_closes(s)
            if len(c) < 16:
                try:
                    c, _, _ = _fetch_chart_raw(s, "3mo")
                except Exception:
                    c = []
            if len(c) >= 16:
                closes_map[s] = c
        pairs: list[tuple[str, str, float]] = []
        valid_syms = list(closes_map.keys())
        for i in range(len(valid_syms)):
            for j in range(i + 1, len(valid_syms)):
                r = compute_return_correlation(closes_map[valid_syms[i]], closes_map[valid_syms[j]])
                if r is not None and r >= threshold:
                    pairs.append((valid_syms[i], valid_syms[j], r))
        pairs.sort(key=lambda item: -item[2])
        return pairs

    def _format_stats_report(
        self,
        bench_7d: dict[str, Any] | None,
        bench_30d: dict[str, Any] | None,
        signal_stats: dict[str, Any],
        rejection_feedback: dict[str, Any] | None = None,
    ) -> str:
        lines = [f"Performance & Signal Stats ({self.env.upper()})"]

        lines.append("\nPortfolio vs S&P 500 (SPY):")
        if bench_7d:
            s7 = f" | SPY {bench_7d['spy_ret_pct']:+.2f}% | Alpha {bench_7d['alpha_pct']:+.2f}%" if bench_7d.get("spy_ret_pct") is not None else ""
            lines.append(f"- 7d ({bench_7d['start_date']}..{bench_7d['end_date']}): Portfolio {bench_7d['portfolio_ret_pct']:+.2f}%{s7}")
        if bench_30d:
            s30 = f" | SPY {bench_30d['spy_ret_pct']:+.2f}% | Alpha {bench_30d['alpha_pct']:+.2f}%" if bench_30d.get("spy_ret_pct") is not None else ""
            lines.append(f"- 30d ({bench_30d['start_date']}..{bench_30d['end_date']}): Portfolio {bench_30d['portfolio_ret_pct']:+.2f}%{s30}")
        if not bench_7d and not bench_30d:
            lines.append("- Collecting daily snapshots (needs at least 2 days of runs).")

        lines.append("\nBUY Proposal Hit-Rate (Last 90d):")
        ex = signal_stats.get("executed") or {}
        sk = signal_stats.get("skipped") or {}
        if ex.get("count", 0) > 0:
            lines.append(
                f"- Executed BUYs ({ex['count']}): {ex['win_rate_pct']:.0f}% wins | avg {ex['avg_ret_pct']:+.2f}%"
            )
        else:
            lines.append("- Executed BUYs: No tracked fills with entry price yet.")
        if sk.get("count", 0) > 0:
            lines.append(
                f"- Skipped/Rejected BUYs ({sk['count']}): {sk['win_rate_pct']:.0f}% would-be wins | avg {sk['avg_ret_pct']:+.2f}%"
            )

        by_sig = signal_stats.get("by_signal") or {}
        if by_sig:
            lines.append("\nSignal Attribution:")
            for tag, s in by_sig.items():
                if s.get("count", 0) > 0:
                    lines.append(
                        f"- {tag} ({s['count']}): {s['win_rate_pct']:.0f}% wins | avg {s['avg_ret_pct']:+.2f}%"
                    )

        if rejection_feedback and int(rejection_feedback.get("total_rejected") or 0) > 0:
            lines.append(f"\nRejection Learning (Last 30d: {rejection_feedback['total_rejected']} rejected):")
            cooled = rejection_feedback.get("cooled_down_tickers") or []
            if cooled:
                lines.append(f"- Cooled-down tickers: {', '.join(cooled[:10])}")
            rc = rejection_feedback.get("reason_counts") or {}
            if rc:
                reason_bits = [
                    f"{_REJECT_REASON_LABELS.get(k, k)} ({v})"
                    for k, v in sorted(rc.items(), key=lambda kv: -kv[1])[:4]
                ]
                lines.append(f"- Top reasons: {', '.join(reason_bits)}")
            sig_rates = rejection_feedback.get("signal_reject_rates") or {}
            high_rej = [
                f"{tag} ({info['reject_rate_pct']:.0f}% rej of {info['total']})"
                for tag, info in sig_rates.items()
                if info.get("total", 0) >= 2 and float(info.get("reject_rate_pct") or 0) >= 50.0
            ]
            if high_rej:
                lines.append(f"- High-reject signals: {', '.join(high_rej)}")

        return "\n".join(lines)

    def _handle_command(self, text: str) -> str:
        parts = text.strip().split()
        if not parts:
            return "Send /help for available commands."

        cmd = parts[0].lower().split("@")[0]

        if cmd in {"/start", "/help"}:
            return (
                f"T212 Human-in-the-Loop Bot ({self.env.upper()} mode)\n\n"
                "Commands:\n"
                "/list - Show PENDING trade proposals\n"
                "/approve <id> - Approve & submit a PENDING proposal\n"
                "/reject <id> [reason] - Reject a PENDING proposal (optional note to teach bot)\n"
                "/portfolio - Deep-dive holdings, weights, sectors, correlation & profit targets\n"
                "/ticker <SYM> - On-demand technical + fundamentals card\n"
                "/stats - Portfolio vs SPY benchmark, signal hit-rate & rejection learning\n"
                "/health - Check monitor heartbeat, last alert & active LLM failover chain\n"
                "/rescan - Rescan T212 cash pot, positions & market watchlist\n"
                "/cash - Check latest T212 cash pot & open positions\n"
                "/status - Show recent proposals summary\n"
                "/help - Show this help message"
            )

        if cmd == "/health":
            active_settings = self.settings or load_settings()
            last_snap = self.storage.get_last_portfolio_snapshot_time()
            last_brief = self.storage.get_last_briefing()
            today_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            todays_triggers = self.storage.get_todays_briefing_triggers(today_utc)
            pending = self.storage.list_proposals(status="PENDING", limit=50)
            cands = _build_llm_candidates(active_settings)
            chain_str = " -> ".join(m for _, _, m in cands) if cands else "None (fallback only)"
            slots_str = ",".join(active_settings.scheduled_briefing_times) or "None"
            lines = [
                f"Bot Health ({self.env.upper()})",
                f"- Last Monitor Poll (UTC): {last_snap or 'Never'}",
                f"- Last Briefing (UTC): {last_brief['timestamp'] if last_brief else 'Never'}",
            ]
            if last_brief:
                lines.append(f"- Last Trigger: {str(last_brief.get('trigger_reason') or '')[:120]}")
            lines.extend(
                [
                    f"- Today's Briefings ({today_utc}): {len(todays_triggers)}",
                    f"- Pending Proposals: {len(pending)}",
                    f"- Schedule ({active_settings.market_timezone}): slots={slots_str} | market_hours_only={active_settings.market_hours_only} | daily_only={active_settings.daily_summary_only}",
                    f"- LLM Chain: {chain_str}",
                ]
            )
            return "\n".join(lines)

        if cmd == "/cash":
            try:
                cash = self.client.get_account_cash()
                positions = self.client.get_positions()
                self.storage.save_portfolio_snapshot(self.env, cash, positions)
                active_settings = self.settings or load_settings()
                ccy = active_settings.account_currency
                free = float(cash.get("free", 0.0) or 0.0)
                invested = float(cash.get("invested", 0.0) or 0.0)
                ppl = float(cash.get("ppl", 0.0) or 0.0)
                total = float(cash.get("total", 0.0) or 0.0)
                return (
                    f"T212 Account ({self.env.upper()}):\n"
                    f"Free Cash: {free:.2f} {ccy}\n"
                    f"Invested: {invested:.2f} {ccy}\n"
                    f"Open P&L: {ppl:+.2f} {ccy}\n"
                    f"Total: {total:.2f} {ccy}\n"
                    f"Open Positions: {len(positions)}"
                )
            except Exception as exc:
                logger.exception("Error refreshing T212 cash pot.")
                return f"Failed to refresh T212 cash pot: {exc}"

        if cmd in {"/portfolio", "/holdings"}:
            try:
                cash = self.client.get_account_cash()
                positions = self.client.get_positions()
                self.storage.save_portfolio_snapshot(self.env, cash, positions)
                active_settings = self.settings or load_settings()
                gbpusd_rate: float | None = None
                try:
                    fx_px, *_ = _fetch_chart_http("GBPUSD=X", range_str="5d")
                    if fx_px and fx_px > 0:
                        gbpusd_rate = float(fx_px)
                except Exception:
                    gbpusd_rate = None
                high_corr_pairs = self._compute_held_correlations(positions, threshold=0.80)
                bench_7d = compute_benchmark_comparison(
                    self.storage.get_benchmark_history(days=14), days=7
                )
                return self._format_portfolio_report(
                    cash=cash,
                    positions=positions,
                    settings=active_settings,
                    gbpusd_rate=gbpusd_rate,
                    high_corr_pairs=high_corr_pairs,
                    benchmark_7d=bench_7d,
                )
            except Exception as exc:
                logger.exception("Error building /portfolio report.")
                return f"Failed to fetch portfolio: {exc}"

        if cmd == "/stats":
            try:
                bench_hist = self.storage.get_benchmark_history(days=35)
                bench_7d = compute_benchmark_comparison(bench_hist, days=7)
                bench_30d = compute_benchmark_comparison(bench_hist, days=30)
                proposals = self.storage.get_proposal_history(days=90)
                cur_prices: dict[str, float] = {}
                syms = list(
                    dict.fromkeys(
                        str(p.get("yahoo_symbol") or t212_to_yahoo_symbol(str(p.get("t212_ticker") or "")))
                        for p in proposals
                        if p.get("yahoo_symbol") or p.get("t212_ticker")
                    )
                )
                for sym in syms[:25]:
                    if not sym:
                        continue
                    try:
                        px, *_ = _fetch_chart_http(sym, range_str="5d")
                        if px and px > 0:
                            cur_prices[sym] = float(px)
                    except Exception:
                        pass
                sig_stats = compute_signal_attribution(proposals, cur_prices)
                rej_fb = self.storage.get_rejection_feedback(days=30)
                return self._format_stats_report(bench_7d, bench_30d, sig_stats, rejection_feedback=rej_fb)
            except Exception as exc:
                logger.exception("Error building /stats report.")
                return f"Failed to build stats: {exc}"

        if cmd in {"/ticker", "/stock"}:
            if len(parts) < 2:
                return "Usage: /ticker <SYMBOL> (e.g. /ticker NVDA or /ticker BARC.L)"
            query = " ".join(parts[1:]).strip()
            q_upper = query.upper()
            meta_map, entries = self._load_watchlist_meta()
            matched = meta_map.get(q_upper)
            if not matched:
                # Match by partial company name in watchlist
                q_low = query.lower()
                for entry in entries:
                    if q_low in entry["name"].lower():
                        matched = entry
                        break
            if matched:
                yahoo_sym = matched["yahoo_symbol"] or t212_to_yahoo_symbol(matched["t212_ticker"])
                t212_sym = matched["t212_ticker"] or None
                name = matched["name"]
                sector = matched["sector"]
            else:
                yahoo_sym = t212_to_yahoo_symbol(q_upper) if "_" in q_upper else q_upper
                t212_sym = q_upper if "_" in q_upper else None
                name = None
                sector = None

            try:
                snap = fetch_symbol_snapshot(
                    yahoo_symbol=yahoo_sym,
                    t212_ticker=t212_sym,
                    name=name,
                    sector=sector,
                )
                earnings_days = fetch_upcoming_earnings_days(yahoo_sym, window_days=30)
                fundamentals = fetch_fundamentals(yahoo_sym)
                tech_4h = fetch_4h_technicals(yahoo_sym)
                return self._format_ticker_card(
                    snap, earnings_days, fundamentals=fundamentals, tech_4h=tech_4h
                )
            except Exception as exc:
                logger.exception("Error fetching /ticker %s.", query)
                return f"Failed to fetch ticker '{query}': {exc}"

        if cmd in {"/rescan", "/scan"}:
            self.send_text("Rescanning Trading 212 cash pot, positions, and market watchlist...")
            try:
                expired = self.storage.expire_pending_proposals()
                if expired:
                    logger.info("Expired %d prior PENDING proposal(s) before manual /rescan.", expired)
                active_settings = self.settings or load_settings()
                run_cycle(
                    settings=active_settings,
                    client=self.client,
                    storage=self.storage,
                    force_analysis=True,
                )
                return "Rescan complete."
            except Exception as exc:
                logger.exception("Error during Telegram /rescan.")
                return f"Rescan failed: {exc}"

        names = load_watchlist_name_map(self.watchlist_path)

        if cmd == "/list":
            pending = self.storage.list_proposals(status="PENDING", limit=15)
            if not pending:
                return "No PENDING trade proposals."
            lines = [f"PENDING Proposals ({self.env.upper()}):"]
            for p in pending:
                num = p.get("daily_num") or p["id"]
                limit_str = f" @ {p['limit_price']}" if p["limit_price"] is not None else ""
                dname = self._display_name(p, names)
                est_cost = p.get("estimated_cost")
                acct_ccy = str(p.get("account_currency") or "").strip()
                cost_str = (
                    f"~{float(est_cost):.2f} {acct_ccy}".strip() + ", "
                    if est_cost is not None
                    else ""
                )
                lines.append(
                    f"\n#{num} | {p['action']} {p['quantity']} {dname} "
                    f"({cost_str}{p['order_type']}{limit_str})\n"
                    f"Reason: {p['reasoning']}\n"
                    f"-> /approve {num}  or  /reject {num}"
                )
            return "\n".join(lines)

        if cmd == "/status":
            recent = self.storage.list_proposals(limit=10)
            if not recent:
                return "No trade proposals recorded yet."
            lines = [f"Recent Proposals ({self.env.upper()}):"]
            for p in recent:
                num = p.get("daily_num") or p["id"]
                oid = f" (order {p['t212_order_id']})" if p.get("t212_order_id") else ""
                dname = self._display_name(p, names)
                lines.append(
                    f"#{num} [{p['status']}] {p['action']} {p['quantity']} {dname}{oid}"
                )
            return "\n".join(lines)

        if cmd == "/reject":
            if len(parts) < 2 or not parts[1].isdigit():
                return "Usage: /reject <proposal_id> [optional reason]"
            num = int(parts[1])
            reason = " ".join(parts[2:]).strip()[:160] if len(parts) > 2 else None
            pid = self.storage.resolve_proposal_id(num)
            if pid is not None and self.storage.reject_proposal(pid, reason=reason):
                if reason:
                    return f"Proposal #{num} marked REJECTED (learned: {reason})."
                return (
                    f"Proposal #{num} marked REJECTED.\n"
                    f"Why did you reject it? Tap a reason below (or use /reject {num} <note>) so future scans learn from it:"
                )
            return f"Could not reject #{num} (not found or not PENDING)."

        if cmd == "/approve":
            if len(parts) != 2 or not parts[1].isdigit():
                return "Usage: /approve <proposal_id>"
            num = int(parts[1])
            pid = self.storage.resolve_proposal_id(num)
            prop = self.storage.get_proposal(pid) if pid is not None else None
            if not prop or pid is None:
                return f"Proposal #{num} not found."
            if prop["status"] != "PENDING":
                return f"Refused: Proposal #{num} is '{prop['status']}' (must be PENDING)."

            ok = approve_and_execute(
                proposal_id=pid,
                storage=self.storage,
                client=self.client,
                env=self.env,
                skip_confirm=True,  # Explicit /approve <id> from authorized chat IS the confirmation
            )
            updated = self.storage.get_proposal(pid) or prop
            if ok:
                return (
                    f"EXECUTED #{num} ({self.env.upper()}):\n"
                    f"{updated['action']} {updated['quantity']} {updated['t212_ticker']}\n"
                    f"Trading 212 Order ID: {updated.get('t212_order_id')}"
                )
            err_raw = str(updated.get("execution_response_json") or "Check server logs.")
            if "complex-instrument-trading-restricted" in err_raw:
                dname = self._display_name(updated, names)
                return (
                    f"FAILED #{num} ({dname}):\n"
                    "Trading 212 blocked this order because it is classified as a 'complex instrument' "
                    "(e.g. physical gold ETC, GDR, or specialist thematic ETF).\n\n"
                    "To enable trading it: open the Trading 212 mobile app, search for this ticker, "
                    "tap Buy, and complete the one-time Appropriateness Assessment quiz — or /reject "
                    "this proposal."
                )
            if updated.get("status") == "PENDING" and (
                "rate_limited" in err_raw or "TooManyRequests" in err_raw or "(429)" in err_raw
            ):
                dname = self._display_name(updated, names)
                return (
                    f"RATE LIMITED #{num} ({dname}):\n"
                    "Trading 212 temporarily rate-limited order submissions (HTTP 429) even after auto-retry.\n"
                    f"Proposal #{num} is still PENDING (not lost) — wait ~10 seconds and tap Approve or send /approve {num} again."
                )
            return (
                f"FAILED #{num} (status={updated['status']}):\n"
                f"{err_raw}"
            )

        return "Unknown command. Send /help for available commands."

    def _answer_callback_query(self, callback_id: str, text: str = "") -> None:
        try:
            requests.post(
                f"{self.base_url}/answerCallbackQuery",
                json={"callback_query_id": callback_id, "text": text[:180]},
                timeout=10,
            )
        except Exception as exc:
            logger.debug("answerCallbackQuery failed: %s", exc)

    def _handle_callback_query(self, cq: dict[str, Any]) -> None:
        cq_id = str(cq.get("id") or "")
        msg = cq.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id") or (cq.get("from") or {}).get("id") or "").strip()
        if chat_id != self.allowed_chat_id:
            logger.warning("Ignored unauthorized Telegram callback_query from chat_id=%s", chat_id)
            return

        data = str(cq.get("data") or "").strip()
        if ":" not in data:
            self._answer_callback_query(cq_id)
            return

        if data.startswith("rreason:"):
            parts = data.split(":", 2)
            if len(parts) != 3 or not parts[1].isdigit():
                self._answer_callback_query(cq_id)
                return
            pid = int(parts[1])
            reason = parts[2].strip()[:160]
            ok = self.storage.set_rejection_reason(pid, reason)
            label = _REJECT_REASON_LABELS.get(reason, reason)
            prop = self.storage.get_proposal(pid)
            num = (prop.get("daily_num") or pid) if prop else pid
            sym = (prop.get("yahoo_symbol") or prop.get("t212_ticker") or "") if prop else ""
            if ok:
                self._answer_callback_query(cq_id, f"Saved: {label}")
                sym_str = f" ({sym})" if sym else ""
                self.send_text(
                    f"Feedback saved for #{num}{sym_str}: {label}. Future scans will learn from this."
                )
            else:
                self._answer_callback_query(cq_id, "Could not save feedback.")
            return

        action, raw_id = data.split(":", 1)
        if action not in {"approve", "reject"} or not raw_id.isdigit():
            self._answer_callback_query(cq_id)
            return

        logger.info("Authorized Telegram inline button: %s %s", action, raw_id)
        self._answer_callback_query(cq_id, f"Processing {action} #{raw_id}...")
        resolved_pid = self.storage.resolve_proposal_id(int(raw_id)) if action == "reject" else None
        reply = self._handle_command(f"/{action} {raw_id}")
        reply_markup = (
            _build_reject_reason_keyboard(resolved_pid)
            if action == "reject" and resolved_pid is not None and "marked REJECTED" in reply
            else None
        )
        self.send_text(reply, reply_markup=reply_markup)

    def poll_once(self, timeout: int = 30) -> None:
        params: dict[str, Any] = {
            "timeout": timeout,
            "allowed_updates": json.dumps(["message", "callback_query"]),
        }
        if self._offset is not None:
            params["offset"] = self._offset

        resp = requests.get(
            f"{self.base_url}/getUpdates",
            params=params,
            timeout=timeout + 10,
        )
        if not resp.ok:
            logger.warning("getUpdates HTTP %s: %s", resp.status_code, resp.text[:200])
            time.sleep(5)
            return

        data = resp.json()
        for update in data.get("result", []):
            self._offset = int(update["update_id"]) + 1
            if update.get("callback_query"):
                self._handle_callback_query(update["callback_query"])
                continue

            msg = update.get("message") or {}
            chat_id = str((msg.get("chat") or {}).get("id", "")).strip()
            text = str(msg.get("text", "")).strip()

            if not chat_id or not text:
                continue

            if chat_id != self.allowed_chat_id:
                logger.warning("Ignored unauthorized Telegram message from chat_id=%s", chat_id)
                continue

            logger.info("Authorized Telegram command: %s", text)
            msg_parts = text.strip().split()
            cmd = msg_parts[0].lower().split("@")[0] if msg_parts else ""
            reject_pid = (
                self.storage.resolve_proposal_id(int(msg_parts[1]))
                if cmd == "/reject" and len(msg_parts) == 2 and msg_parts[1].isdigit()
                else None
            )
            reply = self._handle_command(text)
            reply_markup = None
            if cmd == "/list":
                pending = self.storage.list_proposals(status="PENDING", limit=15)
                reply_markup = build_telegram_inline_keyboard(pending)
            elif cmd == "/reject" and reject_pid is not None and "marked REJECTED" in reply:
                reply_markup = _build_reject_reason_keyboard(reject_pid)
            self.send_text(reply, reply_markup=reply_markup)

    def run_forever(self) -> None:
        logger.info(
            "Telegram bot started (env=%s, authorized_chat_id=%s)",
            self.env,
            self.allowed_chat_id,
        )
        self.send_text(f"T212 Telegram Bot online ({self.env.upper()} mode). Send /help for commands.")
        while not _SHUTDOWN:
            try:
                self.poll_once(timeout=30)
            except Exception:
                logger.exception("Error in Telegram polling loop; retrying in 5s.")
                time.sleep(5)


def main() -> int:
    settings = load_settings()
    configure_logging(settings.log_level)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    storage = Storage(settings.db_path)
    client = Trading212Client(
        api_key=settings.t212_api_key,
        api_secret=settings.t212_api_secret,
        base_url=settings.t212_base_url,
    )
    bot = TelegramBot(
        bot_token=settings.telegram_bot_token,
        allowed_chat_id=settings.telegram_chat_id,
        storage=storage,
        client=client,
        env=settings.t212_env,
        watchlist_path=settings.watchlist_path,
        settings=settings,
    )
    bot.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
