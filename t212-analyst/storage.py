"""SQLite persistence layer for snapshots, briefings, and trade proposals."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Storage:
    """Thread-safe / process-safe SQLite store with atomic proposal locking."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        try:
            yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    env TEXT NOT NULL,
                    free_cash REAL NOT NULL,
                    total_cash REAL,
                    invested REAL,
                    ppl REAL,
                    positions_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS market_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    t212_ticker TEXT,
                    price REAL,
                    prev_close REAL,
                    change_pct REAL,
                    volume REAL,
                    news_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS briefings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    trigger_reason TEXT NOT NULL,
                    summary_markdown TEXT NOT NULL,
                    raw_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trade_proposals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    briefing_id INTEGER REFERENCES briefings(id),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    t212_ticker TEXT NOT NULL,
                    yahoo_symbol TEXT,
                    action TEXT NOT NULL CHECK(action IN ('BUY', 'SELL', 'HOLD')),
                    quantity REAL NOT NULL,
                    order_type TEXT NOT NULL CHECK(order_type IN ('MARKET', 'LIMIT')),
                    limit_price REAL,
                    reasoning TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING'
                        CHECK(status IN ('PENDING', 'APPROVED_IN_FLIGHT', 'EXECUTED', 'FAILED', 'REJECTED', 'EXPIRED')),
                    idempotency_key TEXT NOT NULL UNIQUE,
                    t212_order_id TEXT,
                    execution_response_json TEXT,
                    daily_num INTEGER,
                    proposal_date TEXT,
                    estimated_cost REAL,
                    account_currency TEXT,
                    entry_price REAL,
                    signal_tags TEXT,
                    rejection_reason TEXT
                );

                CREATE TABLE IF NOT EXISTS benchmark_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_date TEXT NOT NULL UNIQUE,
                    timestamp TEXT NOT NULL,
                    env TEXT NOT NULL,
                    total_equity REAL NOT NULL,
                    invested REAL NOT NULL,
                    free_cash REAL NOT NULL,
                    ppl REAL NOT NULL,
                    spy_price REAL
                );

                CREATE INDEX IF NOT EXISTS idx_proposals_status
                    ON trade_proposals(status);
                CREATE INDEX IF NOT EXISTS idx_briefings_ts
                    ON briefings(timestamp);
                """
            )
            for alter_sql in (
                "ALTER TABLE trade_proposals ADD COLUMN daily_num INTEGER;",
                "ALTER TABLE trade_proposals ADD COLUMN proposal_date TEXT;",
                "ALTER TABLE trade_proposals ADD COLUMN estimated_cost REAL;",
                "ALTER TABLE trade_proposals ADD COLUMN account_currency TEXT;",
                "ALTER TABLE trade_proposals ADD COLUMN entry_price REAL;",
                "ALTER TABLE trade_proposals ADD COLUMN signal_tags TEXT;",
                "ALTER TABLE trade_proposals ADD COLUMN rejection_reason TEXT;",
            ):
                try:
                    conn.execute(alter_sql)
                except sqlite3.OperationalError:
                    pass

    def save_benchmark_snapshot(
        self,
        env: str,
        cash_data: dict[str, Any],
        spy_price: float | None,
        snapshot_date: str | None = None,
    ) -> None:
        now = utc_now_iso()
        sdate = snapshot_date or now[:10]
        free = float(cash_data.get("free", 0.0) or 0.0)
        invested = float(cash_data.get("invested", 0.0) or 0.0)
        total = float(cash_data.get("total") or (free + invested) or 0.0)
        ppl = float(cash_data.get("ppl", 0.0) or 0.0)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO benchmark_snapshots
                    (snapshot_date, timestamp, env, total_equity, invested, free_cash, ppl, spy_price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(snapshot_date) DO UPDATE SET
                    timestamp = excluded.timestamp,
                    env = excluded.env,
                    total_equity = excluded.total_equity,
                    invested = excluded.invested,
                    free_cash = excluded.free_cash,
                    ppl = excluded.ppl,
                    spy_price = COALESCE(excluded.spy_price, benchmark_snapshots.spy_price)
                """,
                (sdate, now, env, total, invested, free, ppl, spy_price),
            )

    def get_benchmark_history(self, days: int = 35) -> list[dict[str, Any]]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM benchmark_snapshots
                WHERE snapshot_date >= ?
                ORDER BY snapshot_date ASC
                """,
                (cutoff,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_portfolio_snapshot(
        self,
        env: str,
        cash_data: dict[str, Any],
        positions: list[dict[str, Any]],
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO portfolio_snapshots
                    (timestamp, env, free_cash, total_cash, invested, ppl, positions_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now_iso(),
                    env,
                    float(cash_data.get("free", 0.0) or 0.0),
                    cash_data.get("total"),
                    cash_data.get("invested"),
                    cash_data.get("ppl"),
                    json.dumps(positions),
                ),
            )
            return int(cur.lastrowid)

    def save_market_snapshots(self, quotes: list[dict[str, Any]]) -> None:
        ts = utc_now_iso()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO market_snapshots
                    (timestamp, symbol, t212_ticker, price, prev_close, change_pct, volume, news_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        ts,
                        q["yahoo_symbol"],
                        q.get("t212_ticker"),
                        q.get("price"),
                        q.get("prev_close"),
                        q.get("change_pct"),
                        q.get("volume"),
                        json.dumps(q.get("news", [])),
                    )
                    for q in quotes
                ],
            )

    def get_last_briefing_date(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT timestamp FROM briefings ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            return str(row["timestamp"])[:10]

    def get_last_briefing(self) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, timestamp, trigger_reason FROM briefings ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    def get_last_portfolio_snapshot_time(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT timestamp FROM portfolio_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()
            return str(row["timestamp"]) if row else None

    def get_todays_briefing_triggers(self, date_prefix: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT trigger_reason FROM briefings WHERE timestamp LIKE ?",
                (f"{date_prefix}%",),
            ).fetchall()
            return [str(r["trigger_reason"]) for r in rows]

    def get_todays_briefing_events(self, date_prefix: str) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT timestamp, trigger_reason FROM briefings WHERE timestamp LIKE ? ORDER BY id ASC",
                (f"{date_prefix}%",),
            ).fetchall()
            return [{"timestamp": str(r["timestamp"]), "trigger_reason": str(r["trigger_reason"])} for r in rows]

    def get_todays_proposals(self, date_prefix: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT daily_num, t212_ticker, yahoo_symbol, action, quantity,
                       order_type, limit_price, status
                FROM trade_proposals
                WHERE proposal_date = ? OR created_at LIKE ?
                ORDER BY id ASC
                """,
                (date_prefix, f"{date_prefix}%"),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_todays_pending_proposals(self, date_prefix: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM trade_proposals
                WHERE status = 'PENDING' AND (proposal_date = ? OR created_at LIKE ?)
                ORDER BY id ASC
                """,
                (date_prefix, f"{date_prefix}%"),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_executed_proposals(self, days: int = 7) -> list[dict[str, Any]]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM trade_proposals
                WHERE status = 'EXECUTED' AND updated_at >= ?
                ORDER BY id DESC
                """,
                (cutoff,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_proposal_history(self, days: int = 90) -> list[dict[str, Any]]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM trade_proposals
                WHERE action = 'BUY' AND created_at >= ?
                ORDER BY id DESC
                """,
                (cutoff,),
            ).fetchall()
            return [dict(r) for r in rows]

    def save_briefing_and_proposals(
        self,
        trigger_reason: str,
        summary_markdown: str,
        raw_payload: dict[str, Any],
        ideas: list[dict[str, Any]],
    ) -> tuple[int, list[int]]:
        now = utc_now_iso()
        today = now[:10]
        proposal_ids: list[int] = []
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    INSERT INTO briefings (timestamp, trigger_reason, summary_markdown, raw_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    (now, trigger_reason, summary_markdown, json.dumps(raw_payload)),
                )
                briefing_id = int(cur.lastrowid)

                # Expire stale PENDING proposals from previous days so daily #1..N never collide
                conn.execute(
                    """
                    UPDATE trade_proposals
                    SET status = 'EXPIRED', updated_at = ?
                    WHERE status = 'PENDING' AND (proposal_date IS NULL OR proposal_date < ?)
                    """,
                    (now, today),
                )

                row = conn.execute(
                    "SELECT COALESCE(MAX(daily_num), 0) AS max_num FROM trade_proposals WHERE proposal_date = ?",
                    (today,),
                ).fetchone()
                next_daily_num = int(row["max_num"]) + 1 if row else 1

                for idea in ideas:
                    action = str(idea.get("action", "HOLD")).upper()
                    qty = float(idea.get("quantity", 0) or 0)
                    # Only create actionable proposals for BUY/SELL with positive quantity
                    if action not in {"BUY", "SELL"} or qty <= 0:
                        continue
                    order_type = str(idea.get("order_type", "MARKET")).upper()
                    if order_type not in {"MARKET", "LIMIT"}:
                        order_type = "MARKET"
                    limit_price = idea.get("limit_price")
                    if order_type == "MARKET":
                        limit_price = None

                    est_cost = idea.get("estimated_cost")
                    acct_ccy = idea.get("account_currency")
                    entry_price = idea.get("entry_price")
                    raw_tags = idea.get("signal_tags")
                    if isinstance(raw_tags, list):
                        signal_tags = ",".join(str(t) for t in raw_tags if t)
                    elif raw_tags:
                        signal_tags = str(raw_tags)
                    else:
                        signal_tags = None

                    p_cur = conn.execute(
                        """
                        INSERT INTO trade_proposals (
                            briefing_id, created_at, updated_at, t212_ticker, yahoo_symbol,
                            action, quantity, order_type, limit_price, reasoning,
                            status, idempotency_key, daily_num, proposal_date,
                            estimated_cost, account_currency, entry_price, signal_tags
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            briefing_id,
                            now,
                            now,
                            idea["t212_ticker"],
                            idea.get("yahoo_symbol"),
                            action,
                            abs(qty),
                            order_type,
                            float(limit_price) if limit_price is not None else None,
                            idea.get("reasoning", ""),
                            str(uuid.uuid4()),
                            next_daily_num,
                            today,
                            float(est_cost) if est_cost is not None else None,
                            str(acct_ccy) if acct_ccy else None,
                            float(entry_price) if entry_price is not None else None,
                            signal_tags,
                        ),
                    )
                    next_daily_num += 1
                    proposal_ids.append(int(p_cur.lastrowid))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return briefing_id, proposal_ids

    def resolve_proposal_id(self, num: int) -> int | None:
        """Resolve a user-facing daily_num (for PENDING) or internal id to the row id."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id FROM trade_proposals
                WHERE status = 'PENDING' AND daily_num = ?
                ORDER BY id DESC LIMIT 1
                """,
                (num,),
            ).fetchone()
            if row:
                return int(row["id"])
            row_by_id = conn.execute(
                "SELECT id FROM trade_proposals WHERE id = ?", (num,)
            ).fetchone()
            return int(row_by_id["id"]) if row_by_id else None

    def list_proposals(self, status: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM trade_proposals WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status.upper(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM trade_proposals ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_proposal(self, proposal_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM trade_proposals WHERE id = ?", (proposal_id,)
            ).fetchone()
            return dict(row) if row else None

    def claim_proposal_for_execution(self, proposal_id: int) -> dict[str, Any] | None:
        """Atomically transition PENDING -> APPROVED_IN_FLIGHT.

        Returns the proposal dict if this caller won the lock, or None if already
        claimed, executed, rejected, or missing.
        """
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    """
                    UPDATE trade_proposals
                    SET status = 'APPROVED_IN_FLIGHT', updated_at = ?
                    WHERE id = ? AND status = 'PENDING'
                    """,
                    (now, proposal_id),
                )
                if cur.rowcount != 1:
                    conn.execute("ROLLBACK")
                    return None
                row = conn.execute(
                    "SELECT * FROM trade_proposals WHERE id = ?", (proposal_id,)
                ).fetchone()
                conn.execute("COMMIT")
                return dict(row) if row else None
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_proposal_result(
        self,
        proposal_id: int,
        status: str,
        t212_order_id: str | None = None,
        response_payload: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE trade_proposals
                SET status = ?, updated_at = ?, t212_order_id = ?, execution_response_json = ?
                WHERE id = ?
                """,
                (
                    status,
                    now,
                    t212_order_id,
                    json.dumps(response_payload) if response_payload is not None else None,
                    proposal_id,
                ),
            )

    def reject_proposal(self, proposal_id: int, reason: str | None = None) -> bool:
        now = utc_now_iso()
        clean_reason = reason.strip()[:160] if reason and reason.strip() else None
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE trade_proposals
                SET status = 'REJECTED', updated_at = ?, rejection_reason = COALESCE(?, rejection_reason)
                WHERE id = ? AND status = 'PENDING'
                """,
                (now, clean_reason, proposal_id),
            )
            return cur.rowcount == 1

    def set_rejection_reason(self, proposal_id: int, reason: str) -> bool:
        now = utc_now_iso()
        clean_reason = reason.strip()[:160]
        if not clean_reason:
            return False
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE trade_proposals
                SET rejection_reason = ?, updated_at = ?
                WHERE id = ? AND status = 'REJECTED'
                """,
                (clean_reason, now, proposal_id),
            )
            return cur.rowcount == 1

    def get_rejection_feedback(self, days: int = 30) -> dict[str, Any]:
        """Summarize recent user rejections so the bot learns which tickers and signals to avoid."""
        now_dt = datetime.now(timezone.utc)
        cutoff = (now_dt - timedelta(days=days)).isoformat()
        cutoff_14d = (now_dt - timedelta(days=14)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, t212_ticker, yahoo_symbol, action, status, signal_tags, rejection_reason, updated_at
                FROM trade_proposals
                WHERE status IN ('REJECTED', 'EXECUTED') AND updated_at >= ?
                ORDER BY id DESC
                """,
                (cutoff,),
            ).fetchall()

        rejected_rows = [dict(r) for r in rows if r["status"] == "REJECTED"]
        ticker_counts_30d: dict[str, int] = {}
        ticker_counts_14d: dict[str, int] = {}
        reason_counts: dict[str, int] = {}
        cooled_down: set[str] = set()
        recent: list[dict[str, Any]] = []

        for r in rejected_rows:
            sym = str(r.get("yahoo_symbol") or r.get("t212_ticker") or "").strip()
            t212 = str(r.get("t212_ticker") or "").strip()
            reason = str(r.get("rejection_reason") or "unspecified").strip()
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

            for key in {k for k in (sym, t212) if k}:
                ticker_counts_30d[key] = ticker_counts_30d.get(key, 0) + 1
                if str(r.get("updated_at") or "") >= cutoff_14d:
                    ticker_counts_14d[key] = ticker_counts_14d.get(key, 0) + 1
                    if ticker_counts_14d[key] >= 2:
                        cooled_down.add(key)
                if reason == "dislike_stock":
                    cooled_down.add(key)

            if len(recent) < 12:
                recent.append(
                    {
                        "sym": sym or t212,
                        "t212": t212,
                        "act": r.get("action"),
                        "reason": reason,
                        "signals": r.get("signal_tags") or "",
                        "date": str(r.get("updated_at") or "")[:10],
                    }
                )

        # Compute per-signal rejection rate across EXECUTED + REJECTED proposals
        sig_counts: dict[str, dict[str, int]] = {}
        for r in rows:
            raw_tags = str(r["signal_tags"] or "").strip()
            if not raw_tags:
                continue
            st = str(r["status"])
            for tag in [t.strip() for t in raw_tags.split(",") if t.strip()]:
                bucket = sig_counts.setdefault(tag, {"executed": 0, "rejected": 0})
                if st == "EXECUTED":
                    bucket["executed"] += 1
                elif st == "REJECTED":
                    bucket["rejected"] += 1

        signal_reject_rates: dict[str, dict[str, Any]] = {}
        for tag, c in sorted(sig_counts.items()):
            tot = c["executed"] + c["rejected"]
            if tot > 0:
                signal_reject_rates[tag] = {
                    "executed": c["executed"],
                    "rejected": c["rejected"],
                    "reject_rate_pct": round((c["rejected"] / tot) * 100.0, 1),
                }

        return {
            "total_rejected": len(rejected_rows),
            "recent": recent,
            "ticker_counts": ticker_counts_30d,
            "cooled_down_tickers": sorted(cooled_down),
            "reason_counts": reason_counts,
            "signal_reject_rates": signal_reject_rates,
        }

    def expire_pending_proposals(self) -> int:
        """Expire all currently PENDING proposals (used on manual /rescan)."""
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE trade_proposals
                SET status = 'EXPIRED', updated_at = ?
                WHERE status = 'PENDING'
                """,
                (now,),
            )
            return cur.rowcount
