"""Unit tests for t212-analyst core safety, rate-limiting, and workflow logic."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

try:
    from zoneinfo import ZoneInfo
except ImportError:
    from backports.zoneinfo import ZoneInfo  # type: ignore[no-redef]

import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analyst import evaluate_trigger, generate_briefing  # noqa: E402
from config import Settings, load_settings  # noqa: E402
from executor import approve_and_execute  # noqa: E402
from storage import Storage  # noqa: E402
from t212_client import OrderUncertainError, Trading212Client  # noqa: E402


def _make_settings(tmp_path: Path, **overrides: object) -> Settings:
    base = {
        "t212_api_key": "test_key",
        "t212_api_secret": "test_secret",
        "t212_env": "demo",
        "monitor_interval_minutes": 15,
        "market_hours_only": True,
        "market_timezone": "America/New_York",
        "market_open_hour": 9,
        "market_open_minute": 30,
        "market_close_hour": 16,
        "market_close_minute": 0,
        "price_move_threshold_pct": 2.0,
        "daily_summary_only": False,
        "scheduled_briefing_times": ("10:00", "15:30"),
        "daily_summary_hour": 16,
        "daily_summary_minute": 15,
        "llm_api_key": "",
        "llm_base_url": "https://api.openai.com/v1",
        "llm_model": "gpt-4o-mini",
        "discord_webhook_url": "",
        "telegram_bot_token": "",
        "telegram_chat_id": "",
        "db_path": tmp_path / "test.db",
        "watchlist_path": tmp_path / "watchlist.json",
        "log_level": "INFO",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


def test_default_env_is_demo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("T212_ENV", raising=False)
    settings = load_settings(env_file=tmp_path / "nonexistent.env")
    assert settings.t212_env == "demo"
    assert settings.t212_base_url == "https://demo.trading212.com/api/v0"


def test_threshold_gating_skips_quiet_market(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    snaps = [
        {"yahoo_symbol": "AAPL", "change_pct": 0.4, "move_threshold_pct": 2.0, "catalysts": []},
        {"yahoo_symbol": "MSFT", "change_pct": -1.1, "move_threshold_pct": 2.0, "catalysts": []},
    ]
    morning = datetime(2026, 11, 17, 10, 30, tzinfo=ZoneInfo("America/New_York"))
    assert evaluate_trigger(snaps, last_briefing_date="2026-11-16", settings=settings, now=morning) is None


def test_threshold_gating_triggers_on_move_and_daily_summary(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    snaps = [
        {"yahoo_symbol": "NVDA", "change_pct": 3.5, "move_threshold_pct": 2.0, "catalysts": []},
    ]
    morning = datetime(2026, 11, 17, 10, 30, tzinfo=ZoneInfo("America/New_York"))
    reason = evaluate_trigger(snaps, last_briefing_date="2026-11-16", settings=settings, now=morning)
    assert reason is not None and "NVDA moved +3.50%" in reason

    quiet_snaps = [
        {"yahoo_symbol": "AAPL", "change_pct": 0.2, "move_threshold_pct": 2.0, "catalysts": []},
    ]
    eod = datetime(2026, 11, 17, 16, 20, tzinfo=ZoneInfo("America/New_York"))
    daily_reason = evaluate_trigger(
        quiet_snaps, last_briefing_date="2026-11-16", settings=settings, now=eod
    )
    assert daily_reason is not None and "Daily summary" in daily_reason


def test_fallback_briefing_without_llm_key(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, llm_api_key="")
    md, raw = generate_briefing(
        settings=settings,
        positions=[{"ticker": "AAPL_US_EQ", "quantity": 2, "averagePrice": 200, "currentPrice": 210, "ppl": 20}],
        cash_data={"free": 500.0, "ppl": 20.0},
        market_snapshots=[{"yahoo_symbol": "AAPL", "t212_ticker": "AAPL_US_EQ", "change_pct": 2.5, "catalysts": []}],
        trigger_reason="AAPL moved +2.50%",
    )
    assert "Portfolio P&L Impact" in md
    assert raw["trade_ideas"][0]["action"] == "HOLD"


def test_sell_order_uses_negative_quantity_and_idempotency(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "test.db")
    _, proposal_ids = storage.save_briefing_and_proposals(
        trigger_reason="Test trigger",
        summary_markdown="Summary",
        raw_payload={},
        ideas=[
            {
                "t212_ticker": "AAPL_US_EQ",
                "yahoo_symbol": "AAPL",
                "action": "SELL",
                "quantity": 2.5,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "Take profits",
            }
        ],
    )
    pid = proposal_ids[0]

    mock_session = MagicMock()
    get_resp = MagicMock(ok=True, status_code=200)
    get_resp.json.return_value = []
    post_resp = MagicMock(ok=True, status_code=200, text='{"id": "ord_123"}')
    post_resp.json.return_value = {"id": "ord_123"}
    mock_session.get.return_value = get_resp
    mock_session.post.return_value = post_resp

    client = Trading212Client("k", "s", session=mock_session)
    with patch("t212_client.time.sleep"):
        ok = approve_and_execute(pid, storage, client, env="demo", skip_confirm=True)
        assert ok is True

        # Second attempt MUST be blocked by idempotency state
        ok_second = approve_and_execute(pid, storage, client, env="demo", skip_confirm=True)
        assert ok_second is False

    assert mock_session.post.call_count == 1
    sent_payload = mock_session.post.call_args.kwargs["json"]
    assert sent_payload == {"ticker": "AAPL_US_EQ", "quantity": -2.5}


def test_timeout_marks_failed_and_never_retries(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "test.db")
    _, proposal_ids = storage.save_briefing_and_proposals(
        trigger_reason="Test timeout",
        summary_markdown="Summary",
        raw_payload={},
        ideas=[
            {
                "t212_ticker": "MSFT_US_EQ",
                "yahoo_symbol": "MSFT",
                "action": "BUY",
                "quantity": 1.0,
                "order_type": "LIMIT",
                "limit_price": 400.0,
                "reasoning": "Dip buy",
            }
        ],
    )
    pid = proposal_ids[0]

    mock_session = MagicMock()
    get_resp = MagicMock(ok=True, status_code=200)
    get_resp.json.return_value = []
    mock_session.get.return_value = get_resp
    mock_session.post.side_effect = requests.Timeout("Read timed out")

    client = Trading212Client("k", "s", session=mock_session)
    with patch("t212_client.time.sleep"):
        ok = approve_and_execute(pid, storage, client, env="demo", skip_confirm=True)
        assert ok is False

    assert mock_session.post.call_count == 1
    prop = storage.get_proposal(pid)
    assert prop is not None and prop["status"] == "FAILED"


def test_client_order_uncertain_error_on_timeout() -> None:
    mock_session = MagicMock()
    mock_session.post.side_effect = requests.Timeout("timed out")
    client = Trading212Client("k", "s", session=mock_session)
    with pytest.raises(OrderUncertainError):
        client.place_market_order("AAPL_US_EQ", 1.0)


def test_dynamic_buy_sizing_splits_cash_pot_and_converts_currency(tmp_path: Path) -> None:
    from analyst import _apply_dynamic_buy_sizing

    settings = _make_settings(
        tmp_path,
        account_currency="GBP",
        cash_buffer_pct=5.0,
        max_single_buy_pct=50.0,
        min_trade_amount=5.0,
    )
    # 1000 GBP free -> 950 GBP deployable after 5% buffer
    cash_data = {"free": 1000.0}
    macro_context = {"indicators": [{"symbol": "GBPUSD=X", "value": 1.25}]}
    market_snapshots = [
        {"yahoo_symbol": "AAPL", "t212_ticker": "AAPL_US_EQ", "price": 250.0, "currency": "USD"},
        {"yahoo_symbol": "AZN.L", "t212_ticker": "AZN_L_EQ", "price": 10000.0, "currency": "GBp"},
    ]
    raw = {
        "trade_ideas": [
            {
                "t212_ticker": "AAPL_US_EQ",
                "yahoo_symbol": "AAPL",
                "action": "BUY",
                "allocation_pct": 40.0,
                "quantity": 1.0,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "Strong momentum",
            },
            {
                "t212_ticker": "AZN_L_EQ",
                "yahoo_symbol": "AZN.L",
                "action": "BUY",
                "allocation_pct": 40.0,
                "quantity": 1.0,
                "order_type": "LIMIT",
                "limit_price": 9500.0,
                "reasoning": "Pullback support",
            },
        ]
    }
    sized = _apply_dynamic_buy_sizing(
        raw=raw,
        cash_data=cash_data,
        market_snapshots=market_snapshots,
        settings=settings,
        macro_context=macro_context,
    )
    aapl, azn = sized["trade_ideas"]
    # AAPL: 40% of 950 GBP = 380 GBP. $250 / 1.25 = 200 GBP/share -> 1.9 shares
    assert aapl["quantity"] == pytest.approx(1.9, rel=1e-4)
    assert aapl["estimated_cost"] == pytest.approx(380.0, rel=1e-2)
    # AZN: 40% of 950 GBP = 380 GBP. 9500 GBp limit = 95 GBP/share -> 4.0 shares
    assert azn["quantity"] == pytest.approx(4.0, rel=1e-4)
    assert azn["estimated_cost"] == pytest.approx(380.0, rel=1e-2)


def test_dynamic_buy_sizing_normalizes_over_100_and_reserves_pending(tmp_path: Path) -> None:
    from analyst import _apply_dynamic_buy_sizing

    settings = _make_settings(
        tmp_path,
        account_currency="USD",
        cash_buffer_pct=0.0,
        max_single_buy_pct=60.0,
        min_trade_amount=5.0,
    )
    # 1000 USD free, but 200 USD already reserved by a PENDING BUY -> 800 USD deployable
    cash_data = {"free": 1000.0}
    market_snapshots = [
        {"yahoo_symbol": "NVDA", "t212_ticker": "NVDA_US_EQ", "price": 100.0, "currency": "USD"},
        {"yahoo_symbol": "MSFT", "t212_ticker": "MSFT_US_EQ", "price": 400.0, "currency": "USD"},
        {"yahoo_symbol": "GOOGL", "t212_ticker": "GOOGL_US_EQ", "price": 200.0, "currency": "USD"},
    ]
    todays_proposals = [
        {
            "t212_ticker": "NVDA_US_EQ",
            "yahoo_symbol": "NVDA",
            "action": "BUY",
            "quantity": 2.0,
            "order_type": "MARKET",
            "limit_price": None,
            "status": "PENDING",
        }
    ]
    # Two BUYs with no allocation_pct -> equal 50/50 split of 800 USD = 400 USD each
    raw = {
        "trade_ideas": [
            {
                "t212_ticker": "MSFT_US_EQ",
                "yahoo_symbol": "MSFT",
                "action": "BUY",
                "quantity": 1.0,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "Cloud growth",
            },
            {
                "t212_ticker": "GOOGL_US_EQ",
                "yahoo_symbol": "GOOGL",
                "action": "BUY",
                "quantity": 1.0,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "AI search",
            },
        ]
    }
    sized = _apply_dynamic_buy_sizing(
        raw=raw,
        cash_data=cash_data,
        market_snapshots=market_snapshots,
        settings=settings,
        todays_proposals=todays_proposals,
    )
    msft, googl = sized["trade_ideas"]
    assert msft["quantity"] == pytest.approx(1.0, rel=1e-4)   # 400 / 400
    assert googl["quantity"] == pytest.approx(2.0, rel=1e-4)  # 400 / 200


def test_sector_diversified_focus_prevents_single_sector_crowding() -> None:
    from analyst import _select_sector_diversified_focus

    # 6 high-volatility Tech stocks with big moves + 1 each from Healthcare, Financials, Defense
    snaps = [
        {"yahoo_symbol": f"TECH{i}", "t212_ticker": f"TECH{i}_US_EQ", "sector": "Technology & AI", "change_pct": 8.0 - i * 0.1, "catalysts": ["news"]}
        for i in range(6)
    ] + [
        {"yahoo_symbol": "LLY", "t212_ticker": "LLY_US_EQ", "sector": "Healthcare", "change_pct": 0.4, "catalysts": []},
        {"yahoo_symbol": "JPM", "t212_ticker": "JPM_US_EQ", "sector": "Financials", "change_pct": 0.3, "catalysts": []},
        {"yahoo_symbol": "LMT", "t212_ticker": "LMT_US_EQ", "sector": "Defense & Space", "change_pct": 0.2, "catalysts": []},
    ]

    selected, compact = _select_sector_diversified_focus(snaps, held_tickers=set(), limit=5)
    selected_sectors = {m["sector"] for m in selected}
    assert selected_sectors == {"Technology & AI", "Healthcare", "Financials", "Defense & Space"}
    assert len(selected) == 5
    assert len(compact) == 4


def test_five_year_compounder_pullback_prioritized_and_returns_computed() -> None:
    from analyst import _select_sector_diversified_focus
    from market_data import _compute_technicals

    # 800 trading days (~3.2y) rising from 100 to 250 (+150%)
    closes = [100.0 + (150.0 * i / 799.0) for i in range(800)]
    tech = _compute_technicals(closes, [1_000_000.0] * 800)
    assert tech["return_5y_pct"] == pytest.approx(150.0, rel=1e-2)
    assert tech["return_1y_pct"] is not None and tech["return_1y_pct"] > 0

    snaps = [
        {
            "yahoo_symbol": "WEAK",
            "t212_ticker": "WEAK_US_EQ",
            "sector": "Healthcare",
            "price": 50.0,
            "change_pct": 1.5,
            "catalysts": [],
            "technicals": {"return_5y_pct": -10.0, "return_20d_pct": 1.0, "rsi_14": 60.0},
        },
        {
            "yahoo_symbol": "LLY",
            "t212_ticker": "LLY_US_EQ",
            "sector": "Healthcare",
            "price": 800.0,
            "change_pct": -0.5,
            "catalysts": [],
            "technicals": {"return_5y_pct": 220.0, "return_20d_pct": -3.0, "rsi_14": 42.0, "sma_50": 830.0},
        },
    ]
    selected, _ = _select_sector_diversified_focus(snaps, held_tickers=set(), limit=1)
    assert selected[0]["yahoo_symbol"] == "LLY"


def test_event_trigger_cooldown_skips_recent_symbol(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, event_trigger_cooldown_minutes=180)
    snaps = [
        {"yahoo_symbol": "NVDA", "change_pct": 3.8, "move_threshold_pct": 2.0, "catalysts": []},
        {"yahoo_symbol": "AAPL", "change_pct": 2.5, "move_threshold_pct": 2.0, "catalysts": []},
    ]
    now_et = datetime(2026, 11, 27, 11, 0, tzinfo=ZoneInfo("America/New_York"))
    # NVDA triggered 30 minutes ago (15:30 UTC vs 16:00 UTC) -> on cooldown; AAPL is fresh
    recent = [
        {
            "timestamp": "2026-11-27T15:30:00+00:00",
            "trigger_reason": "NVDA moved +3.50% (threshold +/-2.0%)",
        }
    ]
    reason = evaluate_trigger(
        snaps,
        last_briefing_date="2026-11-26",
        settings=settings,
        now=now_et,
        todays_triggers=[recent[0]["trigger_reason"]],
        recent_briefings=recent,
    )
    assert reason is not None
    assert "NVDA" not in reason
    assert "AAPL moved +2.50%" in reason


def test_five_year_history_cache_uses_5d_on_second_call() -> None:
    import market_data

    market_data._HISTORY_5Y_CACHE.clear()
    calls: list[str] = []

    def fake_raw(sym: str, range_str: str):
        calls.append(range_str)
        if range_str == "5y":
            return [100.0 + i for i in range(10)], [1000.0] * 10, "USD"
        return [108.0, 110.5], [1000.0, 1200.0], "USD"

    with patch.object(market_data, "_fetch_chart_raw", side_effect=fake_raw):
        p1, _, _, _, _, _ = market_data._fetch_chart_http("TEST_CACHE", range_str="5y")
        p2, _, _, _, _, _ = market_data._fetch_chart_http("TEST_CACHE", range_str="5y")

    assert calls == ["5y", "5d"]
    assert p1 == 109.0
    assert p2 == 110.5


def test_combined_morning_and_evening_buy_suggestions_in_alert() -> None:
    from notifier import format_notification_message

    morning_buy = {
        "id": 1,
        "daily_num": 1,
        "action": "BUY",
        "quantity": 1.5,
        "yahoo_symbol": "LLY",
        "t212_ticker": "LLY_US_EQ",
        "order_type": "MARKET",
        "limit_price": None,
        "estimated_cost": 380.0,
        "account_currency": "GBP",
    }
    evening_buy = {
        "id": 2,
        "daily_num": 2,
        "action": "BUY",
        "quantity": 2.0,
        "yahoo_symbol": "JPM",
        "t212_ticker": "JPM_US_EQ",
        "order_type": "LIMIT",
        "limit_price": 240.0,
        "estimated_cost": 285.0,
        "account_currency": "GBP",
    }
    msg = format_notification_message(
        trigger_reason="Scheduled briefing [slot 15:30]",
        summary_markdown="### Trade Ideas\n- **BUY 2.0 JPMorgan Chase & Co. (JPM)**",
        proposal_ids=[2],
        env="demo",
        proposals=[evening_buy],
        all_pending_proposals=[morning_buy, evening_buy],
        name_map={"LLY": "Eli Lilly and Co. (LLY)", "JPM": "JPMorgan Chase & Co. (JPM)"},
    )
    assert "Pending BUY Suggestions" in msg
    assert "#1  Eli Lilly and Co. (LLY)" in msg
    assert "~380.00 GBP  |  1.5 shares  |  MARKET" in msg
    assert "/approve 1   |   /reject 1" in msg
    assert "#2  JPMorgan Chase & Co. (JPM)  [NEW]" in msg
    assert "~285.00 GBP  |  2.0 shares  |  LIMIT @ 240.0" in msg
    assert "/approve 2   |   /reject 2" in msg


def test_resolve_ticker_prevents_404_on_lse_suffix(tmp_path: Path) -> None:
    storage = Storage(tmp_path / "test.db")
    _, proposal_ids = storage.save_briefing_and_proposals(
        trigger_reason="Test LSE ticker",
        summary_markdown="Summary",
        raw_payload={},
        ideas=[
            {
                "t212_ticker": "BA_L_EQ",
                "yahoo_symbol": "BA.L",
                "action": "BUY",
                "quantity": 10.0,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "Defense",
            }
        ],
    )
    pid = proposal_ids[0]

    mock_session = MagicMock()
    inst_resp = MagicMock(ok=True, status_code=200)
    inst_resp.json.return_value = [
        {"ticker": "BAl_EQ", "shortName": "BA.", "currencyCode": "GBX"},
        {"ticker": "BA_US_EQ", "shortName": "BA", "currencyCode": "USD"},
    ]
    orders_resp = MagicMock(ok=True, status_code=200)
    orders_resp.json.return_value = []
    post_resp = MagicMock(ok=True, status_code=200, text='{"id": "ord_ba"}')
    post_resp.json.return_value = {"id": "ord_ba"}

    mock_session.get.side_effect = [inst_resp, orders_resp]
    mock_session.post.return_value = post_resp

    client = Trading212Client("k", "s", session=mock_session)
    with patch("t212_client.time.sleep"):
        ok = approve_and_execute(pid, storage, client, env="live", skip_confirm=True)
    assert ok is True
    sent_payload = mock_session.post.call_args.kwargs["json"]
    assert sent_payload["ticker"] == "BAl_EQ"


def test_telegram_bot_cash_and_rescan_commands(tmp_path: Path) -> None:
    from telegram_bot import TelegramBot

    settings = _make_settings(tmp_path, account_currency="GBP")
    storage = Storage(settings.db_path)
    client = MagicMock()
    client.get_account_cash.return_value = {
        "free": 750.50,
        "invested": 1200.0,
        "ppl": 45.25,
        "total": 1995.75,
    }
    client.get_positions.return_value = [{"ticker": "AAPL_US_EQ", "quantity": 2}]

    bot = TelegramBot(
        bot_token="tok",
        allowed_chat_id="12345",
        storage=storage,
        client=client,
        env="live",
        watchlist_path=settings.watchlist_path,
        settings=settings,
    )

    cash_reply = bot._handle_command("/cash")
    assert "Free Cash: 750.50 GBP" in cash_reply
    assert "Open Positions: 1" in cash_reply

    # Seed an old PENDING proposal and confirm /rescan expires it for a clean slate
    _, old_ids = storage.save_briefing_and_proposals(
        trigger_reason="Morning",
        summary_markdown="Old",
        raw_payload={},
        ideas=[{"t212_ticker": "LLY_US_EQ", "yahoo_symbol": "LLY", "action": "BUY", "quantity": 1.0, "order_type": "MARKET", "reasoning": "Old"}],
    )

    with patch.object(bot, "send_text") as mock_send, \
         patch("telegram_bot.run_cycle") as mock_run_cycle:
        rescan_reply = bot._handle_command("/rescan")

    assert rescan_reply == "Rescan complete."
    assert storage.get_proposal(old_ids[0])["status"] == "EXPIRED"
    mock_send.assert_called_once()
    mock_run_cycle.assert_called_once_with(
        settings=settings,
        client=client,
        storage=storage,
        force_analysis=True,
    )


def test_quantity_precision_mismatch_auto_truncates_and_succeeds() -> None:
    mock_session = MagicMock()
    inst_resp = MagicMock(ok=True, status_code=200)
    inst_resp.json.return_value = [{"ticker": "LLY_US_EQ", "minTradeQuantity": 0.0001}]
    mock_session.get.return_value = inst_resp

    reject_resp = MagicMock(
        ok=False,
        status_code=400,
        text='{"type":"/api-errors/quantity-precision-mismatch","status":400,"detail":"invalid quantity precision 3"}',
    )
    ok_resp = MagicMock(ok=True, status_code=200, text='{"id": "ord_ok"}')
    ok_resp.json.return_value = {"id": "ord_ok"}
    mock_session.post.side_effect = [reject_resp, ok_resp]

    client = Trading212Client("k", "s", session=mock_session)
    with patch("t212_client.time.sleep"):
        res = client.place_limit_order("LLY_US_EQ", 1.2345, limit_price=800.123)

    assert res == {"id": "ord_ok"}
    assert mock_session.post.call_count == 2
    first_payload = mock_session.post.call_args_list[0].kwargs["json"]
    second_payload = mock_session.post.call_args_list[1].kwargs["json"]
    assert first_payload["quantity"] == 1.2345
    assert first_payload["limitPrice"] == 800.12
    assert second_payload["quantity"] == 1.234


def test_complex_instrument_error_returns_friendly_telegram_guide(tmp_path: Path) -> None:
    from telegram_bot import TelegramBot

    settings = _make_settings(tmp_path)
    storage = Storage(settings.db_path)
    _, pids = storage.save_briefing_and_proposals(
        trigger_reason="Gold",
        summary_markdown="Summary",
        raw_payload={},
        ideas=[{"t212_ticker": "SGLNl_EQ", "yahoo_symbol": "SGLN.L", "action": "BUY", "quantity": 5.0, "order_type": "LIMIT", "limit_price": 4200.0, "reasoning": "Gold hedge"}],
    )

    mock_session = MagicMock()
    get_resp = MagicMock(ok=True, status_code=200)
    get_resp.json.return_value = []
    mock_session.get.return_value = get_resp
    mock_session.post.return_value = MagicMock(
        ok=False,
        status_code=400,
        text='{"type":"/api-errors/complex-instrument-trading-restricted-a-v-u-s-u-k","status":400,"detail":"Trading with complex instruments is restricted"}',
    )

    client = Trading212Client("k", "s", session=mock_session)
    bot = TelegramBot("tok", "123", storage, client, env="live", watchlist_path=settings.watchlist_path, settings=settings)
    with patch("t212_client.time.sleep"):
        reply = bot._handle_command("/approve 1")

    assert "Appropriateness Assessment" in reply
    assert storage.get_proposal(pids[0])["status"] == "FAILED"


def test_ema_100_200_buy_opp_and_vslrt_indicators(tmp_path: Path) -> None:
    from market_data import _compute_technicals, _compute_vslrt

    # 1. Single red day inside a steady uptrend (e.g. Costco -2% day) must NOT falsely trigger VSLRT oversold
    costco_like = [900.0 + (0.3 * i) for i in range(219)] + [945.0]
    _, _, costco_state = _compute_vslrt(costco_like, [1_000_000.0] * 220, period=20)
    assert costco_state != "oversold"

    # 2. Genuine sustained multi-week selloff below 100/200d MA -> oversold
    closes = [100.0 + (0.5 * i) for i in range(200)] + [200.0 - (3.5 * i) for i in range(20)]
    vols = [1_000_000.0] * 200 + [2_000_000.0] * 20
    tech = _compute_technicals(closes, vols)

    assert tech["ema_20"] is not None
    assert tech["ema_100"] is not None
    assert tech["ema_200"] is not None
    assert tech["sma_100"] is not None
    assert tech["sma_200"] is not None
    assert tech["ma_buy_opp"] is True
    assert tech["vslrt_state"] == "oversold"
    assert tech["vslrt_slope_pct"] is not None and tech["vslrt_slope_pct"] < -2.0
    assert tech["vslrt_z"] is not None and tech["vslrt_z"] <= -1.8

    # 3. Chart 3 pattern: drop below 100/200 EMA then stabilize sideways for 18 days
    # (ST-20 histogram shrinks near 0 while LT-50 orange line stays deeply oversold)
    stabilized = (
        [100.0 + (0.4 * i) for i in range(180)]
        + [172.0 - (2.8 * i) for i in range(15)]
        + [131.0 + (0.1 * i) for i in range(18)]
    )
    tech_stab = _compute_technicals(stabilized, [1_000_000.0] * len(stabilized))
    assert tech_stab["ma_buy_opp"] is True
    assert tech_stab["vslrt_state"] == "oversold"

    # 4. Genuine sustained multi-week rally -> overbought (mirror SELL setup)
    rally_closes = [100.0 + (0.05 * i) for i in range(180)] + [109.0 + (2.5 * i) for i in range(20)]
    slope_ob, z_ob, state_ob = _compute_vslrt(rally_closes, [1_000_000.0] * 200, period=20)
    assert state_ob == "overbought"
    assert slope_ob is not None and slope_ob > 2.0
    assert z_ob is not None and z_ob >= 1.6

    # 5. evaluate_trigger fires on VSLRT oversold
    settings = _make_settings(tmp_path)
    morning = datetime(2026, 12, 5, 10, 30, tzinfo=ZoneInfo("America/New_York"))
    snaps = [{"yahoo_symbol": "NVDA", "change_pct": -0.8, "move_threshold_pct": 2.0, "catalysts": [], "technicals": tech}]
    reason = evaluate_trigger(snaps, last_briefing_date="2026-12-04", settings=settings, now=morning)
    assert reason is not None and "VSLRT" in reason and "oversold" in reason


def test_profit_taking_trigger_only_no_drawdown_sell(tmp_path: Path) -> None:
    from analyst import evaluate_trigger

    settings = _make_settings(tmp_path)
    morning = datetime(2026, 12, 7, 10, 30, tzinfo=ZoneInfo("America/New_York"))
    snaps = [{"yahoo_symbol": "AAPL", "change_pct": 0.5, "move_threshold_pct": 3.0, "catalysts": []}]

    # Drawdown (-30%) must NOT trigger a sell
    losing_positions = [
        {"ticker": "AAPL_US_EQ", "quantity": 2.0, "averagePrice": 200.0, "currentPrice": 140.0, "ppl": -120.0}
    ]
    reason_loss = evaluate_trigger(
        snaps, last_briefing_date="2026-12-07", settings=settings, now=morning, positions=losing_positions
    )
    assert reason_loss is None

    # Profit (+25% >= 20%) MUST trigger profit-taking
    winning_positions = [
        {"ticker": "AAPL_US_EQ", "quantity": 2.0, "averagePrice": 100.0, "currentPrice": 125.0, "ppl": 50.0}
    ]
    reason_gain = evaluate_trigger(
        snaps, last_briefing_date="2026-12-07", settings=settings, now=morning, positions=winning_positions
    )
    assert reason_gain is not None and "profit target" in reason_gain and "AAPL_US_EQ" in reason_gain


def test_concentration_guardrail_caps_buy(tmp_path: Path) -> None:
    from analyst import _apply_dynamic_buy_sizing

    settings = _make_settings(tmp_path, account_currency="GBP", cash_buffer_pct=0.0, max_single_buy_pct=50.0, min_trade_amount=5.0)
    # Total portfolio = 500 free + 500 invested = 1000. 20% max weight = 200.
    # AAPL already has 180 value (18% weight), so max additional BUY is 20 -> quantity capped at 0.2.
    cash_data = {"free": 500.0, "invested": 500.0, "total": 1000.0, "currency": "GBP"}
    positions = [
        {"ticker": "AAPL_US_EQ", "quantity": 1.8, "averagePrice": 90.0, "currentPrice": 100.0, "ppl": 18.0}
    ]
    snaps = [{"yahoo_symbol": "AAPL", "t212_ticker": "AAPL_US_EQ", "price": 100.0, "currency": "GBP", "change_pct": -1.0, "technicals": {}}]
    raw = {
        "trade_ideas": [
            {
                "action": "BUY",
                "t212_ticker": "AAPL_US_EQ",
                "yahoo_symbol": "AAPL",
                "order_type": "LIMIT",
                "quantity": 1.5,
                "limit_price": 100.0,
                "reasoning": "Dip buy",
            }
        ]
    }
    res = _apply_dynamic_buy_sizing(raw, cash_data, snaps, settings, positions=positions)
    prop = res["trade_ideas"][0]
    # Headroom is 200 - 180 = 20, so quantity is capped at 0.2 (value 20.0)
    assert prop["quantity"] == pytest.approx(0.2, rel=1e-4)


def test_earnings_warning_in_llm_prompt(tmp_path: Path) -> None:
    from analyst import _build_llm_prompt

    settings = _make_settings(tmp_path)
    snaps = [
        {
            "yahoo_symbol": "NVDA",
            "t212_ticker": "NVDA_US_EQ",
            "price": 140.0,
            "change_pct": 1.2,
            "move_threshold_pct": 2.0,
            "catalysts": [],
            "earnings_days": 3,
        }
    ]
    prompt = _build_llm_prompt(
        positions=[],
        cash_data={"free": 500.0, "invested": 0.0, "total": 500.0},
        market_snapshots=snaps,
        macro_context={},
        trigger_reason="Test",
        settings=settings,
    )
    assert '"earnIn":"3d"' in prompt


def test_weekly_friday_scorecard_and_recent_executed(tmp_path: Path) -> None:
    from analyst import build_weekly_scorecard
    from storage import Storage

    storage = Storage(tmp_path / "test.db")
    _, prop_ids = storage.save_briefing_and_proposals(
        trigger_reason="Daily summary",
        summary_markdown="Test",
        raw_payload={"trade_ideas": []},
        ideas=[
            {
                "action": "BUY",
                "t212_ticker": "MSFT_US_EQ",
                "yahoo_symbol": "MSFT",
                "order_type": "LIMIT",
                "quantity": 0.5,
                "limit_price": 400.0,
                "reasoning": "Hold",
            }
        ],
    )
    storage.mark_proposal_result(prop_ids[0], "EXECUTED", t212_order_id="ord-1")
    recent = storage.get_recent_executed_proposals(days=7)
    assert len(recent) == 1
    assert recent[0]["t212_ticker"] == "MSFT_US_EQ"

    positions = [
        {"ticker": "AAPL_US_EQ", "quantity": 1.0, "averagePrice": 100.0, "currentPrice": 120.0, "ppl": 20.0}
    ]
    scorecard = build_weekly_scorecard(positions, recent, [], account_currency="GBP")
    assert "Weekly Friday Scorecard" in scorecard
    assert "AAPL_US_EQ" in scorecard
    assert "BUY 0.5 MSFT" in scorecard


def test_telegram_inline_keyboard_and_callback_query(tmp_path: Path) -> None:
    from notifier import build_telegram_inline_keyboard
    from storage import Storage
    from telegram_bot import TelegramBot
    from unittest.mock import MagicMock

    proposals = [
        {"id": 1, "action": "BUY", "t212_ticker": "AAPL_US_EQ", "quantity": 0.5, "limit_price": 150.0, "currency": "USD"},
    ]
    kb = build_telegram_inline_keyboard(proposals)
    assert kb is not None
    buttons = kb["inline_keyboard"][0]
    assert buttons[0]["callback_data"] == "approve:1"
    assert buttons[1]["callback_data"] == "reject:1"

    storage = Storage(tmp_path / "cb.db")
    _, prop_ids = storage.save_briefing_and_proposals(
        trigger_reason="Test",
        summary_markdown="Test",
        raw_payload={"trade_ideas": []},
        ideas=[
            {
                "action": "BUY",
                "t212_ticker": "AAPL_US_EQ",
                "yahoo_symbol": "AAPL",
                "order_type": "LIMIT",
                "quantity": 0.5,
                "limit_price": 150.0,
                "reasoning": "Test",
            }
        ],
    )
    pid = prop_ids[0]
    settings = _make_settings(tmp_path, telegram_bot_token="tok", telegram_chat_id="12345")
    t212 = MagicMock()
    t212.place_limit_order.return_value = {"id": "order-99"}
    bot = TelegramBot(
        bot_token="tok",
        allowed_chat_id="12345",
        storage=storage,
        client=t212,
        env="demo",
        settings=settings,
    )
    bot._answer_callback_query = MagicMock()
    bot.send_reply = MagicMock()

    # Unauthorized chat_id is ignored
    bot._handle_callback_query(
        {"id": "cq1", "from": {"id": 99999}, "message": {"chat": {"id": 99999}}, "data": f"approve:{pid}"}
    )
    t212.place_limit_order.assert_not_called()

    # Authorized chat_id approves and places order
    bot._handle_callback_query(
        {"id": "cq2", "from": {"id": 12345}, "message": {"chat": {"id": 12345}}, "data": f"approve:{pid}"}
    )
    t212.place_limit_order.assert_called_once()
    assert storage.get_proposal(pid)["status"] == "EXECUTED"


def test_small_cash_pot_concentrates_on_top_buy_instead_of_zeroing_all(tmp_path: Path) -> None:
    from analyst import _apply_dynamic_buy_sizing

    settings = _make_settings(
        tmp_path,
        account_currency="GBP",
        cash_buffer_pct=10.0,
        max_single_buy_pct=50.0,
        min_trade_amount=5.0,
    )
    # 10.77 GBP free -> 9.693 deployable -> can only afford 1 trade >= 5.0 GBP
    cash_data = {"free": 10.77, "invested": 100.0, "total": 110.77}
    snaps = [
        {"yahoo_symbol": "MU", "t212_ticker": "MU_US_EQ", "price": 100.0, "currency": "GBP"},
        {"yahoo_symbol": "VST", "t212_ticker": "VST_US_EQ", "price": 100.0, "currency": "GBP"},
        {"yahoo_symbol": "IONQ", "t212_ticker": "IONQ_US_EQ", "price": 50.0, "currency": "GBP"},
    ]
    raw = {
        "trade_ideas": [
            {"action": "BUY", "t212_ticker": "MU_US_EQ", "yahoo_symbol": "MU", "order_type": "MARKET", "quantity": 0.0, "allocation_pct": 25.0},
            {"action": "BUY", "t212_ticker": "VST_US_EQ", "yahoo_symbol": "VST", "order_type": "MARKET", "quantity": 0.0, "allocation_pct": 20.0},
            {"action": "BUY", "t212_ticker": "IONQ_US_EQ", "yahoo_symbol": "IONQ", "order_type": "MARKET", "quantity": 0.0, "allocation_pct": 20.0},
        ]
    }
    res = _apply_dynamic_buy_sizing(raw, cash_data, snaps, settings)
    mu, vst, ionq = res["trade_ideas"]
    assert mu["quantity"] > 0.0
    assert mu["estimated_cost"] >= 5.0
    assert vst["quantity"] == 0.0
    assert ionq["quantity"] == 0.0


def test_llm_http_413_retries_with_compact_prompt(tmp_path: Path, monkeypatch) -> None:
    import analyst
    from unittest.mock import MagicMock

    settings = _make_settings(tmp_path, llm_api_key="key-123")
    calls: list[int] = []

    def fake_post(url, headers=None, json=None, timeout=60):
        prompt_len = len(json["messages"][1]["content"])
        calls.append(prompt_len)
        resp = MagicMock()
        if len(calls) == 1:
            resp.ok = False
            resp.status_code = 413
            resp.text = "Request too large"
            return resp
        resp.ok = True
        resp.status_code = 200
        resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"portfolio_pnl_impact":"OK","key_news_catalysts":[],"risk_flags":[],"trade_ideas":[]}'
                    }
                }
            ]
        }
        return resp

    monkeypatch.setattr(analyst.requests, "post", fake_post)
    snaps = [
        {"yahoo_symbol": f"S{i}", "t212_ticker": f"S{i}_US_EQ", "price": 100.0, "change_pct": 1.0, "catalysts": ["Big news headline here"], "news": [{"title": "Another headline"}]}
        for i in range(15)
    ]
    md, raw = analyst.generate_briefing(
        settings=settings,
        positions=[],
        cash_data={"free": 100.0},
        market_snapshots=snaps,
        trigger_reason="Test",
    )
    assert len(calls) == 2
    assert calls[1] < calls[0]  # compact retry is strictly smaller
    assert raw["portfolio_pnl_impact"] == "OK"


def test_gemini4_uses_low_reasoning_effort_and_extended_timeout(tmp_path: Path, monkeypatch) -> None:
    import analyst
    from unittest.mock import MagicMock

    settings = _make_settings(
        tmp_path,
        llm_api_key="AIza-test",
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        llm_model="gemini-4-hydrogen",
    )
    captured: dict[str, object] = {}

    def fake_post(url, headers=None, json=None, timeout=60):
        captured["json"] = json
        captured["timeout"] = timeout
        resp = MagicMock()
        resp.ok = True
        resp.status_code = 200
        resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"portfolio_pnl_impact":"OK","key_news_catalysts":[],"risk_flags":[],"trade_ideas":[]}'
                    }
                }
            ]
        }
        return resp

    monkeypatch.setattr(analyst.requests, "post", fake_post)
    analyst.generate_briefing(
        settings=settings,
        positions=[],
        cash_data={"free": 100.0},
        market_snapshots=[],
        trigger_reason="Test",
    )
    assert captured["timeout"] == 150
    assert captured["json"]["reasoning_effort"] == "low"
    assert "temperature" not in captured["json"]


def test_telegram_portfolio_and_ticker_commands(tmp_path: Path, monkeypatch) -> None:
    import json as _json
    import telegram_bot
    from storage import Storage
    from unittest.mock import MagicMock

    wl_path = tmp_path / "watchlist.json"
    wl_path.write_text(
        _json.dumps(
            {
                "tickers": [
                    {
                        "t212_ticker": "NVDA_US_EQ",
                        "yahoo_symbol": "NVDA",
                        "name": "NVIDIA Corp",
                        "sector": "Technology & AI",
                    },
                    {
                        "t212_ticker": "BARC_L_EQ",
                        "yahoo_symbol": "BARC.L",
                        "name": "Barclays plc",
                        "sector": "Financials",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    storage = Storage(tmp_path / "pf.db")
    settings = _make_settings(
        tmp_path,
        account_currency="GBP",
        watchlist_path=wl_path,
        profit_take_pct=20.0,
        max_position_weight_pct=20.0,
    )
    t212 = MagicMock()
    t212.get_account_cash.return_value = {"free": 200.0, "invested": 800.0, "ppl": 60.0, "total": 1000.0}
    t212.get_positions.return_value = [
        {"ticker": "NVDA_US_EQ", "quantity": 2.0, "averagePrice": 100.0, "currentPrice": 125.0, "ppl": 40.0},
        {"ticker": "BARC_L_EQ", "quantity": 50.0, "averagePrice": 2.5, "currentPrice": 2.2, "ppl": -15.0},
    ]

    monkeypatch.setattr(telegram_bot, "_fetch_chart_http", lambda sym, range_str="5d": (1.25, 1.25, 0.0, None, {}, "USD"))
    bot = telegram_bot.TelegramBot(
        bot_token="tok",
        allowed_chat_id="12345",
        storage=storage,
        client=t212,
        env="demo",
        watchlist_path=wl_path,
        settings=settings,
    )

    pf_reply = bot._handle_command("/portfolio")
    assert "Portfolio Deep-Dive (DEMO)" in pf_reply
    assert "NVIDIA Corp (NVDA)" in pf_reply
    assert "Profit target HIT (>= +20%)" in pf_reply
    assert "Barclays plc (BARC.L)" in pf_reply
    assert "Long-term hold (no drawdown sell)" in pf_reply
    assert "Sector Breakdown:" in pf_reply
    assert "Technology & AI:" in pf_reply

    monkeypatch.setattr(
        telegram_bot,
        "fetch_symbol_snapshot",
        lambda yahoo_symbol, t212_ticker=None, name=None, sector=None: {
            "yahoo_symbol": yahoo_symbol,
            "t212_ticker": t212_ticker,
            "name": name or yahoo_symbol,
            "sector": sector or "Other",
            "currency": "USD",
            "price": 130.5,
            "change_pct": -2.4,
            "technicals": {
                "return_5d_pct": -3.1,
                "return_20d_pct": 1.2,
                "return_1y_pct": 45.0,
                "return_5y_pct": 900.0,
                "ema_20": 134.0,
                "ema_100": 131.0,
                "ema_200": 120.0,
                "ma_buy_opp": True,
                "rsi_14": 38.5,
                "volume_ratio_20d": 1.4,
                "pct_from_52w_high": -12.0,
                "vslrt_slope_pct": -1.5,
                "vslrt_z": -2.1,
                "vslrt_state": "oversold",
            },
            "news": [{"title": "NVIDIA announces new AI chip"}],
        },
    )
    monkeypatch.setattr(telegram_bot, "fetch_upcoming_earnings_days", lambda sym, window_days=30: 5)
    monkeypatch.setattr(
        telegram_bot,
        "fetch_4h_technicals",
        lambda sym: {
            "timeframe": "4h",
            "rsi_14": 34.0,
            "ema_20": 132.0,
            "ema_100": 130.8,
            "ema_200": 126.0,
            "ma_buy_opp": True,
            "vslrt_z": -1.95,
            "vslrt_state": "oversold",
            "buy_signal": True,
            "overbought": False,
        },
    )

    tk_reply = bot._handle_command("/ticker nvda")
    assert "NVIDIA Corp (NVDA)" in tk_reply
    assert "BUYING OPPORTUNITY" in tk_reply
    assert "VSLRT:" in tk_reply and "oversold" in tk_reply
    assert "4H Timeframe:" in tk_reply and "4H MA Opp" in tk_reply
    assert "Next Earnings: in 5 day(s) [EARNINGS RISK]" in tk_reply
    assert "Verdict (Daily primary + 4h): Strong Buy Zone (Daily dip confirmed by 4h)" in tk_reply


def test_fundamentals_and_correlation_in_prompt_and_ticker(tmp_path: Path, monkeypatch) -> None:
    from analyst import _build_llm_prompt
    from market_data import compute_high_correlations, compute_return_correlation

    # Identical return trajectory -> correlation 1.0
    closes_a = [100.0 * (1.01 ** i) * (1.0 + (0.02 if i % 2 == 0 else -0.015)) for i in range(40)]
    closes_b = [200.0 * (1.01 ** i) * (1.0 + (0.02 if i % 2 == 0 else -0.015)) for i in range(40)]
    r = compute_return_correlation(closes_a, closes_b)
    assert r is not None and r >= 0.95

    hi = compute_high_correlations(
        ["AMD"], ["NVDA"], closes_by_symbol={"AMD": closes_a, "NVDA": closes_b}, threshold=0.80
    )
    assert "AMD" in hi and hi["AMD"][0][0] == "NVDA"

    settings = _make_settings(tmp_path)
    snaps = [
        {
            "yahoo_symbol": "NVDA",
            "t212_ticker": "NVDA_US_EQ",
            "price": 130.0,
            "change_pct": 1.0,
            "recent_closes": closes_b,
            "fundamentals": {"forward_pe": 32.5, "rev_growth_pct": 45.0, "profit_margin_pct": 55.0, "debt_to_equity": 18.0},
        },
        {
            "yahoo_symbol": "AMD",
            "t212_ticker": "AMD_US_EQ",
            "price": 150.0,
            "change_pct": 1.2,
            "recent_closes": closes_a,
            "fundamentals": {"forward_pe": 28.0, "rev_growth_pct": 15.0, "profit_margin_pct": 12.0, "debt_to_equity": 8.0},
        },
    ]
    prompt = _build_llm_prompt(
        positions=[{"ticker": "NVDA_US_EQ", "quantity": 1.0, "averagePrice": 100.0, "currentPrice": 130.0, "ppl": 30.0}],
        cash_data={"free": 200.0, "invested": 130.0, "total": 330.0},
        market_snapshots=snaps,
        trigger_reason="Test",
        settings=settings,
    )
    assert '"fund":"PE:28.0,Rev:+15%,Mgn:12%,DE:8"' in prompt
    assert '"hiCorr":["NVDA:' in prompt


def test_benchmark_vs_spy_and_signal_attribution_stats_command(tmp_path: Path, monkeypatch) -> None:
    import telegram_bot
    from analyst import compute_benchmark_comparison, compute_signal_attribution
    from storage import Storage
    from unittest.mock import MagicMock

    storage = Storage(tmp_path / "stats.db")
    # Day 1: total 1000, ppl 0, SPY 500
    # Day 8: deposited +500 AND made +100 profit -> total 1600, ppl +100, SPY 510 (+2.0%)
    # Modified Dietz base = 1000 + 0.5 * 500 = 1250 -> portfolio return = 100 / 1250 = +8.0%, alpha = +6.0%
    storage.save_benchmark_snapshot(
        "demo", {"free": 200.0, "invested": 800.0, "total": 1000.0, "ppl": 0.0}, spy_price=500.0, snapshot_date="2026-12-01"
    )
    storage.save_benchmark_snapshot(
        "demo", {"free": 700.0, "invested": 900.0, "total": 1600.0, "ppl": 100.0}, spy_price=510.0, snapshot_date="2026-12-08"
    )
    hist = storage.get_benchmark_history(days=35)
    b7 = compute_benchmark_comparison(hist, days=7)
    assert b7 is not None
    assert b7["portfolio_ret_pct"] == pytest.approx(8.0, abs=0.05)
    assert b7["spy_ret_pct"] == pytest.approx(2.0, abs=0.05)
    assert b7["alpha_pct"] == pytest.approx(6.0, abs=0.05)

    # Save 2 BUY proposals with entry_price & signal_tags: 1 EXECUTED winner, 1 REJECTED loser
    _, pids = storage.save_briefing_and_proposals(
        trigger_reason="Test",
        summary_markdown="Test",
        raw_payload={"trade_ideas": []},
        ideas=[
            {
                "action": "BUY",
                "t212_ticker": "MSFT_US_EQ",
                "yahoo_symbol": "MSFT",
                "order_type": "MARKET",
                "quantity": 0.5,
                "reasoning": "MA dip",
                "entry_price": 400.0,
                "signal_tags": "maBuyOpp,compounder",
            },
            {
                "action": "BUY",
                "t212_ticker": "INTC_US_EQ",
                "yahoo_symbol": "INTC",
                "order_type": "MARKET",
                "quantity": 2.0,
                "reasoning": "Oversold",
                "entry_price": 30.0,
                "signal_tags": "vslrt_oversold",
            },
        ],
    )
    storage.mark_proposal_result(pids[0], "EXECUTED", t212_order_id="ord-1")
    storage.reject_proposal(pids[1])

    props = storage.get_proposal_history(days=90)
    stats = compute_signal_attribution(props, {"MSFT": 440.0, "INTC": 27.0})
    assert stats["executed"]["count"] == 1
    assert stats["executed"]["win_rate_pct"] == 100.0
    assert stats["executed"]["avg_ret_pct"] == pytest.approx(10.0, abs=0.01)
    assert stats["skipped"]["count"] == 1
    assert stats["skipped"]["avg_ret_pct"] == pytest.approx(-10.0, abs=0.01)
    assert stats["by_signal"]["maBuyOpp"]["win_rate_pct"] == 100.0

    # Test /stats Telegram command end-to-end
    monkeypatch.setattr(
        telegram_bot,
        "_fetch_chart_http",
        lambda sym, range_str="5d": (440.0 if sym == "MSFT" else 27.0, 0.0, 0.0, None, {}, "USD"),
    )
    bot = telegram_bot.TelegramBot(
        bot_token="tok",
        allowed_chat_id="12345",
        storage=storage,
        client=MagicMock(),
        env="demo",
        settings=_make_settings(tmp_path),
    )
    reply = bot._handle_command("/stats")
    assert "Performance & Signal Stats (DEMO)" in reply
    assert "Portfolio +8.00% | SPY +2.00% | Alpha +6.00%" in reply
    assert "Executed BUYs (1): 100% wins | avg +10.00%" in reply
    assert "maBuyOpp (1): 100% wins" in reply


def test_llm_503_auto_failover_to_backup_gemini_model(tmp_path: Path, monkeypatch) -> None:
    import analyst
    from unittest.mock import MagicMock

    monkeypatch.setattr(analyst.time, "sleep", lambda _s: None)
    settings = _make_settings(
        tmp_path,
        llm_api_key="AIza-test",
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        llm_model="gemini-4-hydrogen",
    )
    tried_models: list[str] = []

    def fake_post(url, headers=None, json=None, timeout=150):
        model = json["model"]
        tried_models.append(model)
        resp = MagicMock()
        if model == "gemini-4-hydrogen":
            resp.ok = False
            resp.status_code = 503
            resp.text = "This model is currently experiencing high demand."
            return resp
        resp.ok = True
        resp.status_code = 200
        resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"portfolio_pnl_impact":"Recovered via failover","key_news_catalysts":[],"risk_flags":[],"trade_ideas":[]}'
                    }
                }
            ]
        }
        return resp

    monkeypatch.setattr(analyst.requests, "post", fake_post)
    _md, raw = analyst.generate_briefing(
        settings=settings,
        positions=[],
        cash_data={"free": 100.0},
        market_snapshots=[],
        trigger_reason="Test 503",
    )
    assert "gemini-4-hydrogen" in tried_models
    assert "gemini-3.8-flash" in tried_models
    assert raw["portfolio_pnl_impact"] == "Recovered via failover"


def test_scheduled_slot_not_truncated_and_82_positions_capped_and_health(tmp_path: Path) -> None:
    import json as _json
    import telegram_bot
    from analyst import _build_llm_prompt, evaluate_trigger
    from storage import Storage
    from unittest.mock import MagicMock

    settings = _make_settings(
        tmp_path,
        llm_api_key="AIza-test",
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        llm_model="gemini-4-hydrogen",
        scheduled_briefing_times=("10:00", "15:30"),
    )
    # 6 moving stocks + scheduled slot 10:00 -> [slot 10:00] MUST remain in trigger_reason!
    snaps = [
        {"yahoo_symbol": f"S{i}", "t212_ticker": f"S{i}_US_EQ", "change_pct": 5.0, "move_threshold_pct": 2.0, "catalysts": []}
        for i in range(6)
    ]
    morning = datetime(2026, 12, 10, 10, 5, tzinfo=ZoneInfo("America/New_York"))
    reason = evaluate_trigger(
        snaps, last_briefing_date="2026-12-09", settings=settings, now=morning, todays_triggers=[]
    )
    assert reason is not None and "[slot 10:00]" in reason

    # 82 positions -> capped to 25 in LLM prompt with positions_total=82
    many_positions = [
        {"ticker": f"P{i}_US_EQ", "quantity": 1.0, "averagePrice": 100.0, "currentPrice": 105.0, "ppl": 5.0}
        for i in range(82)
    ]
    prompt = _build_llm_prompt(
        positions=many_positions,
        cash_data={"free": 11.92, "invested": 8000.0, "total": 8011.92},
        market_snapshots=snaps,
        trigger_reason="Test",
        settings=settings,
    )
    data_json = _json.loads(prompt.split("DATA:\n", 1)[1])
    assert data_json["positions_total"] == 82
    assert len(data_json["positions"]) == 25

    # /health command reports monitor status & failover chain
    storage = Storage(tmp_path / "health.db")
    storage.save_portfolio_snapshot("live", {"free": 11.92}, many_positions)
    bot = telegram_bot.TelegramBot(
        bot_token="tok",
        allowed_chat_id="12345",
        storage=storage,
        client=MagicMock(),
        env="live",
        settings=settings,
    )
    h = bot._handle_command("/health")
    assert "Bot Health (LIVE)" in h
    assert "gemini-4-hydrogen -> gemini-3.8-flash" in h
    assert "slots=10:00,15:30" in h


def test_4h_and_daily_mtf_buy_timing(tmp_path: Path, monkeypatch) -> None:
    from analyst import _build_llm_prompt, evaluate_trigger
    from market_data import (
        _aggregate_hourly_to_4h,
        _compute_4h_technicals,
        evaluate_mtf_buy_setup,
    )

    # 160 hourly bars -> 40 four-hour candles with a steady pullback at the end
    base_ts = 1760000000 - (1760000000 % 14400)
    timestamps = [base_ts + i * 3600 for i in range(160)]
    closes = [120.0 + (i * 0.2 if i < 120 else 24.0 - (i - 120) * 0.8) for i in range(160)]
    volumes = [1000.0 for _ in range(160)]
    c4, v4 = _aggregate_hourly_to_4h(timestamps, closes, volumes)
    assert len(c4) == 40
    assert v4[0] == pytest.approx(4000.0)

    t4 = _compute_4h_technicals(c4, v4)
    assert t4["timeframe"] == "4h"
    assert t4["rsi_14"] is not None and t4["rsi_14"] < 40.0
    assert t4["buy_signal"] is True

    daily_dip = {"ma_buy_opp": True, "rsi_14": 41.0, "vslrt_state": "neutral"}
    assert evaluate_mtf_buy_setup(daily_dip, t4) == "STRONG_BUY_ZONE"
    assert evaluate_mtf_buy_setup(daily_dip, {"overbought": True, "rsi_14": 72.0}) == "DAILY_DIP_WAIT_4H"
    assert evaluate_mtf_buy_setup({"rsi_14": 55.0}, t4) == "4H_DIP_ENTRY"
    assert evaluate_mtf_buy_setup({"rsi_14": 71.0}, t4) == "WAIT_OVERBOUGHT"

    # evaluate_trigger fires on 4h+1d BUY confluence
    settings = _make_settings(tmp_path)
    morning = datetime(2026, 12, 11, 10, 30, tzinfo=ZoneInfo("America/New_York"))
    snaps = [
        {
            "yahoo_symbol": "NVDA",
            "t212_ticker": "NVDA_US_EQ",
            "price": 115.0,
            "change_pct": -0.5,
            "move_threshold_pct": 2.0,
            "catalysts": [],
            "technicals": daily_dip,
            "technicals_4h": t4,
        }
    ]
    reason = evaluate_trigger(
        snaps, last_briefing_date="2026-12-11", settings=settings, now=morning
    )
    assert reason is not None and "4h+1d BUY confluence" in reason

    # _build_llm_prompt embeds tf4h & mtfBuy: STRONG_BUY_ZONE
    prompt = _build_llm_prompt(
        positions=[],
        cash_data={"free": 200.0, "invested": 0.0, "total": 200.0},
        market_snapshots=snaps,
        trigger_reason="Test",
        settings=settings,
    )
    assert '"mtfBuy":"STRONG_BUY_ZONE"' in prompt
    assert '"tf4h":' in prompt


def test_whole_watchlist_visible_and_live_indicators_beat_5y_history(tmp_path: Path) -> None:
    import json as _json
    from analyst import _build_llm_prompt, _select_sector_diversified_focus

    # 30 generic held positions (including a +2000% 5y stock with NO current dip)
    held_snaps = [
        {
            "yahoo_symbol": f"H{i}",
            "t212_ticker": f"H{i}_US_EQ",
            "sector": "Held Position",
            "price": 100.0,
            "change_pct": 0.5,
            "technicals": {"return_5y_pct": 2000.0 if i == 0 else 40.0, "rsi_14": 58.0, "vslrt_state": "bullish"},
        }
        for i in range(30)
    ]
    # 25 unheld curated watchlist stocks across 5 sectors, with WL0 having a fresh EMA + VSLRT oversold setup
    sectors = ["Healthcare", "Financials", "Defense & Space", "Energy & Nuclear", "Consumer Staples"]
    wl_snaps = [
        {
            "yahoo_symbol": f"WL{i}",
            "t212_ticker": f"WL{i}_US_EQ",
            "sector": sectors[i % len(sectors)],
            "price": 80.0,
            "change_pct": -1.2,
            "technicals": {
                "return_5y_pct": 35.0,
                "rsi_14": 34.0 if i == 0 else 52.0,
                "ma_buy_opp": i == 0,
                "vslrt_state": "oversold" if i == 0 else "bullish",
            },
            "technicals_4h": {},
        }
        for i in range(25)
    ]
    all_snaps = held_snaps + wl_snaps
    held_tickers = {s["t212_ticker"] for s in held_snaps}

    selected, _ = _select_sector_diversified_focus(all_snaps, held_tickers=held_tickers, limit=12)
    sel_syms = {m["yahoo_symbol"] for m in selected}
    # Fresh live indicator setup WL0 MUST make focus_tickers even with 30 held positions
    assert "WL0" in sel_syms
    # All 5 curated watchlist sectors must be represented in focus_tickers
    assert set(sectors).issubset({m["sector"] for m in selected})

    # _build_llm_prompt must expose ALL 25 curated watchlist stocks (focus_tickers + other_watchlist)
    settings = _make_settings(tmp_path)
    positions = [{"ticker": t, "quantity": 1.0, "averagePrice": 90.0, "currentPrice": 100.0, "ppl": 10.0} for t in held_tickers]
    for m in all_snaps:
        m.setdefault("technicals_4h", {})
    prompt = _build_llm_prompt(
        positions=positions,
        cash_data={"free": 200.0, "invested": 3000.0, "total": 3200.0},
        market_snapshots=all_snaps,
        trigger_reason="Test",
        settings=settings,
    )
    data = _json.loads(prompt.split("DATA:\n", 1)[1])
    visible = {x["sym"] for x in data["focus_tickers"]} | set(data.get("other_watchlist", {}).keys())
    for i in range(25):
        assert f"WL{i}" in visible


def test_rejection_learning_feedback_loop(tmp_path):
    """Verify rejection reasons, cooldowns, ranking penalties, LLM memory, and Telegram callbacks."""
    import json as _json
    from analyst import _build_llm_prompt, _select_sector_diversified_focus
    from storage import Storage
    from telegram_bot import TelegramBot

    db = Storage(tmp_path / "rej.db")
    _, (p1, p2, p3) = db.save_briefing_and_proposals(
        trigger_reason="Test",
        summary_markdown="Summary",
        raw_payload={},
        ideas=[
            {
                "action": "BUY",
                "t212_ticker": "COST_US_EQ",
                "yahoo_symbol": "COST",
                "quantity": 1.0,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "Daily VSLRT oversold dip",
                "signal_tags": "vslrt_oversold,ma_buy_opp",
            },
            {
                "action": "BUY",
                "t212_ticker": "COST_US_EQ",
                "yahoo_symbol": "COST",
                "quantity": 1.0,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "Another COST dip",
                "signal_tags": "vslrt_oversold",
            },
            {
                "action": "BUY",
                "t212_ticker": "SMR_US_EQ",
                "yahoo_symbol": "SMR",
                "quantity": 2.0,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "Volatile nuclear dip",
                "signal_tags": "ma_buy_opp",
            },
        ],
    )

    assert db.reject_proposal(p1, reason="bad_indicators") is True
    assert db.reject_proposal(p2) is True
    assert db.set_rejection_reason(p2, "bad_indicators") is True
    assert db.reject_proposal(p3, reason="dislike_stock") is True

    fb = db.get_rejection_feedback(days=30)
    assert fb["total_rejected"] == 3
    assert "COST" in fb["cooled_down_tickers"]  # 2+ rejections
    assert "SMR" in fb["cooled_down_tickers"]   # dislike_stock -> immediate cooldown
    assert fb["reason_counts"]["bad_indicators"] == 2
    assert fb["reason_counts"]["dislike_stock"] == 1
    assert fb["signal_reject_rates"]["vslrt_oversold"]["reject_rate_pct"] == 100.0

    # Ranking penalty demotes cooled-down COST below fresh NVDA with identical indicators
    snaps = [
        {
            "yahoo_symbol": "COST",
            "t212_ticker": "COST_US_EQ",
            "name": "Costco",
            "sector": "Consumer",
            "price": 500.0,
            "change_pct": -1.5,
            "technicals": {"return_5y_pct": 120.0, "rsi_14": 36.0, "ma_buy_opp": True, "vslrt_state": "oversold"},
            "technicals_4h": {},
        },
        {
            "yahoo_symbol": "NVDA",
            "t212_ticker": "NVDA_US_EQ",
            "name": "Nvidia",
            "sector": "Consumer",
            "price": 120.0,
            "change_pct": -1.5,
            "technicals": {"return_5y_pct": 120.0, "rsi_14": 36.0, "ma_buy_opp": True, "vslrt_state": "oversold"},
            "technicals_4h": {},
        },
    ]
    selected, _ = _select_sector_diversified_focus(
        snaps, held_tickers=set(), limit=1, rejected_penalties={"COST": 80.0}
    )
    assert [s["yahoo_symbol"] for s in selected] == ["NVDA"]

    # Prompt includes user_rejection_feedback and LEARN FROM REJECTIONS rule
    settings = _make_settings(tmp_path)
    prompt = _build_llm_prompt(
        positions=[],
        cash_data={"free": 200.0, "invested": 0.0, "total": 200.0},
        market_snapshots=snaps,
        trigger_reason="Test",
        settings=settings,
        rejection_feedback=fb,
    )
    assert "LEARN FROM REJECTIONS" in prompt
    payload = _json.loads(prompt.split("DATA:\n", 1)[1])
    assert "COST" in payload["user_rejection_feedback"]["avoid_cooldown"]
    assert "SMR" in payload["user_rejection_feedback"]["avoid_cooldown"]

    # TelegramBot: /reject with custom reason, inline reject keyboard, and rreason callback
    _, (p4, p5) = db.save_briefing_and_proposals(
        trigger_reason="Test 2",
        summary_markdown="Summary 2",
        raw_payload={},
        ideas=[
            {
                "action": "BUY",
                "t212_ticker": "AAPL_US_EQ",
                "yahoo_symbol": "AAPL",
                "quantity": 1.0,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "Test AAPL",
            },
            {
                "action": "BUY",
                "t212_ticker": "MSFT_US_EQ",
                "yahoo_symbol": "MSFT",
                "quantity": 1.0,
                "order_type": "MARKET",
                "limit_price": None,
                "reasoning": "Test MSFT",
            },
        ],
    )

    class _DummyClient:
        pass

    bot = TelegramBot(
        bot_token="tok",
        allowed_chat_id="123",
        storage=db,
        client=_DummyClient(),  # type: ignore[arg-type]
        env="live",
        settings=settings,
    )
    sent: list[tuple[str, Any]] = []
    bot.send_text = lambda text, reply_markup=None: sent.append((text, reply_markup))  # type: ignore[method-assign]
    bot._answer_callback_query = lambda cq_id, text="": None  # type: ignore[method-assign]

    # /reject with inline custom reason
    res_custom = bot._handle_command(f"/reject {p4} VSLRT looked wrong on TradingView")
    assert "learned: VSLRT looked wrong on TradingView" in res_custom
    assert db.get_proposal(p4)["rejection_reason"] == "VSLRT looked wrong on TradingView"

    # Inline button reject -> sends 4-button reason keyboard
    bot._handle_callback_query(
        {"id": "cq1", "message": {"chat": {"id": "123"}}, "data": f"reject:{p5}"}
    )
    assert len(sent) == 1
    assert "marked REJECTED" in sent[0][0]
    assert sent[0][1] is not None
    buttons = [b["callback_data"] for row in sent[0][1]["inline_keyboard"] for b in row]
    assert f"rreason:{p5}:bad_indicators" in buttons

    # Tap "Indicators off" callback -> saves rejection_reason
    bot._handle_callback_query(
        {"id": "cq2", "message": {"chat": {"id": "123"}}, "data": f"rreason:{p5}:bad_indicators"}
    )
    assert db.get_proposal(p5)["rejection_reason"] == "bad_indicators"
    assert "Indicators off" in sent[1][0]

    # /stats report includes Rejection Learning section
    stats_text = bot._format_stats_report(None, None, {"executed": {}, "skipped": {}, "by_signal": {}}, rejection_feedback=db.get_rejection_feedback(days=30))
    assert "Rejection Learning" in stats_text
    assert "COST" in stats_text


def test_top_5_buy_shortlist_cap_keeps_highest_conviction_and_preserves_sells(tmp_path):
    """Verify Top 5 default BUY cap, dynamic expansion up to Top 10 on strong setups, and SELL preservation."""
    from analyst import _apply_dynamic_buy_sizing, _build_llm_prompt

    settings = _make_settings(tmp_path)
    assert settings.max_buy_ideas == 5
    assert settings.max_buy_ideas_burst == 10

    # 1) Ordinary setups (no strong indicator burst) -> condensed to Top 5 BUYs, SELL + HOLD preserved
    snaps = [
        {
            "yahoo_symbol": f"STK{i}",
            "t212_ticker": f"STK{i}_US_EQ",
            "name": f"Stock {i}",
            "sector": "Tech",
            "price": 100.0,
            "currency": "GBP",
            "change_pct": -1.0,
            "technicals": {},
            "technicals_4h": {},
        }
        for i in range(1, 9)
    ]
    raw = {
        "trade_ideas": [
            {"t212_ticker": f"STK{i}_US_EQ", "yahoo_symbol": f"STK{i}", "action": "BUY", "allocation_pct": float(i * 5), "quantity": 0.0, "order_type": "MARKET", "limit_price": None, "reasoning": f"Buy {i}"}
            for i in range(1, 9)
        ]
        + [
            {"t212_ticker": "SELL1_US_EQ", "yahoo_symbol": "SELL1", "action": "SELL", "allocation_pct": 0.0, "quantity": 1.0, "order_type": "MARKET", "limit_price": None, "reasoning": "Profit take"},
            {"t212_ticker": "HOLD1_US_EQ", "yahoo_symbol": "HOLD1", "action": "HOLD", "allocation_pct": 0.0, "quantity": 0.0, "order_type": "MARKET", "limit_price": None, "reasoning": "Hold"},
        ]
    }

    sized = _apply_dynamic_buy_sizing(
        raw=raw,
        cash_data={"free": 500.0, "invested": 1000.0, "total": 1500.0},
        market_snapshots=snaps,
        settings=settings,
    )
    buys = [i for i in sized["trade_ideas"] if i["action"] == "BUY"]
    sells = [i for i in sized["trade_ideas"] if i["action"] == "SELL"]
    holds = [i for i in sized["trade_ideas"] if i["action"] == "HOLD"]

    assert len(buys) == 5
    assert {b["yahoo_symbol"] for b in buys} == {"STK4", "STK5", "STK6", "STK7", "STK8"}
    assert all(b["quantity"] > 0 for b in buys)
    assert len(sells) == 1
    assert len(holds) == 1

    # 2) Strong indicator setups across 8 stocks (out of 12 BUYs) -> dynamically expands to 8 BUYs (<=10) & keeps all SELLs
    burst_snaps = [
        {
            "yahoo_symbol": f"B{i}",
            "t212_ticker": f"B{i}_US_EQ",
            "name": f"Burst {i}",
            "sector": "Tech",
            "price": 50.0,
            "currency": "GBP",
            "change_pct": -2.0,
            "technicals": (
                {"ma_buy_opp": True, "vslrt_state": "oversold", "rsi_14": 34.0}
                if i <= 8
                else {}
            ),
            "technicals_4h": {},
        }
        for i in range(1, 13)
    ]
    raw_burst = {
        "trade_ideas": [
            {"t212_ticker": f"B{i}_US_EQ", "yahoo_symbol": f"B{i}", "action": "BUY", "allocation_pct": 10.0, "quantity": 0.0, "order_type": "MARKET", "limit_price": None, "reasoning": f"Buy B{i}"}
            for i in range(1, 13)
        ]
        + [
            {"t212_ticker": "SELL1_US_EQ", "yahoo_symbol": "SELL1", "action": "SELL", "allocation_pct": 0.0, "quantity": 1.0, "order_type": "MARKET", "limit_price": None, "reasoning": "Profit take 1"},
            {"t212_ticker": "SELL2_US_EQ", "yahoo_symbol": "SELL2", "action": "SELL", "allocation_pct": 0.0, "quantity": 2.0, "order_type": "MARKET", "limit_price": None, "reasoning": "Profit take 2"},
        ]
    }
    sized_burst = _apply_dynamic_buy_sizing(
        raw=raw_burst,
        cash_data={"free": 1000.0, "invested": 2000.0, "total": 3000.0},
        market_snapshots=burst_snaps,
        settings=settings,
    )
    burst_buys = [i for i in sized_burst["trade_ideas"] if i["action"] == "BUY"]
    burst_sells = [i for i in sized_burst["trade_ideas"] if i["action"] == "SELL"]
    assert len(burst_buys) == 8
    assert {b["yahoo_symbol"] for b in burst_buys} == {f"B{i}" for i in range(1, 9)}
    assert len(burst_sells) == 2

    prompt = _build_llm_prompt(
        positions=[],
        cash_data={"free": 500.0, "invested": 0.0, "total": 500.0},
        market_snapshots=snaps,
        trigger_reason="Test",
        settings=settings,
    )
    assert "SHORTLIST CAP (Top 5 BUYs, dynamic up to 10 + ALWAYS include SELLs)" in prompt


def test_order_429_auto_retries_and_preserves_pending_when_exhausted(tmp_path, monkeypatch):
    """Verify HTTP 429 on POST orders auto-retries safely, and reverts to PENDING if exhausted."""
    from executor import approve_and_execute
    from storage import Storage
    from t212_client import RateLimitError, Trading212Client
    from telegram_bot import TelegramBot

    # Speed up sleeps in test
    monkeypatch.setattr("t212_client.time.sleep", lambda _s: None)

    class _Resp:
        def __init__(self, status_code: int, body: dict | None = None, text: str = "", headers: dict | None = None):
            self.status_code = status_code
            self._body = body or {}
            self.text = text or (str(body) if body else "")
            self.headers = headers or {}
            self.ok = 200 <= status_code < 300

        def json(self):
            return self._body

    # 1) First call 429, second call 200 -> succeeds automatically
    calls = {"n": 0}

    class _SessionRetrySuccess:
        def __init__(self):
            self.headers = {}
            self.auth = None

        def get(self, url, timeout=15.0):
            if "instruments" in url:
                return _Resp(200, [{"ticker": "NVDA_US_EQ", "minTradeQuantity": 0.001}])
            return _Resp(200, [])

        def post(self, url, json=None, timeout=15.0):
            calls["n"] += 1
            if calls["n"] == 1:
                return _Resp(
                    429,
                    text='{"code":"BusinessException","context":{"type":"TooManyRequests"},"errorMessage":"too many requests"}',
                    headers={"Retry-After": "1"},
                )
            return _Resp(200, {"id": 99901, "status": "NEW"})

    client_ok = Trading212Client("k", "s", session=_SessionRetrySuccess())
    res = client_ok.place_limit_order("NVDA_US_EQ", 0.5, 120.0)
    assert res["id"] == 99901
    assert calls["n"] == 2

    # 2) All 3 attempts return 429 -> raises RateLimitError, executor keeps proposal PENDING, Telegram gives friendly guide
    class _SessionAlways429:
        def __init__(self):
            self.headers = {}
            self.auth = None

        def get(self, url, timeout=15.0):
            if "instruments" in url:
                return _Resp(200, [{"ticker": "NVDA_US_EQ", "minTradeQuantity": 0.001}])
            return _Resp(200, [])

        def post(self, url, json=None, timeout=15.0):
            return _Resp(
                429,
                text='{"code":"BusinessException","context":{"type":"TooManyRequests"},"errorMessage":"too many requests"}',
            )

    db = Storage(tmp_path / "rl.db")
    _, (pid,) = db.save_briefing_and_proposals(
        trigger_reason="Test 429",
        summary_markdown="Summary",
        raw_payload={},
        ideas=[
            {
                "action": "BUY",
                "t212_ticker": "NVDA_US_EQ",
                "yahoo_symbol": "NVDA",
                "quantity": 0.5,
                "order_type": "LIMIT",
                "limit_price": 120.0,
                "reasoning": "Test limit order",
            }
        ],
    )
    client_429 = Trading212Client("k", "s", session=_SessionAlways429())
    settings = _make_settings(tmp_path)
    bot = TelegramBot(
        bot_token="tok",
        allowed_chat_id="123",
        storage=db,
        client=client_429,
        env="live",
        settings=settings,
    )
    reply = bot._handle_command(f"/approve {pid}")
    assert "RATE LIMITED" in reply
    assert "still PENDING" in reply
    assert db.get_proposal(pid)["status"] == "PENDING"


def test_gemini_failover_chain_excludes_retired_2_5_and_summarizes_all_errors(tmp_path, monkeypatch):
    """Verify gemini-2.5-flash-lite is replaced by active models and fallback flag lists every model's status."""
    from dataclasses import replace
    from analyst import _build_llm_candidates, generate_briefing

    monkeypatch.setattr("analyst.time.sleep", lambda _s: None)
    base_settings = _make_settings(tmp_path)
    settings = replace(
        base_settings,
        llm_api_key="test-key",
        llm_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        llm_model="gemini-4-neon",
    )

    models = [m for _, _, m in _build_llm_candidates(settings)]
    assert "gemini-2.5-flash-lite" not in models
    assert models == [
        "gemini-4-neon",
        "gemini-3.8-flash",
        "gemini-helium",
        "gemini-4-hydrogen",
        "gemini-3.5-flash-lite",
    ]

    class _FakeResp:
        def __init__(self, code: int):
            self.status_code = code
            self.ok = False
            self.text = f"err {code}"

    def _fake_post(url, headers=None, json=None, timeout=150):
        m = (json or {}).get("model", "")
        if m == "gemini-4-neon":
            return _FakeResp(503)
        return _FakeResp(429)

    monkeypatch.setattr("analyst.requests.post", _fake_post)
    _md, raw = generate_briefing(
        settings=settings,
        positions=[],
        cash_data={"free": 10.0, "invested": 0.0, "total": 10.0},
        market_snapshots=[],
        trigger_reason="Test",
    )
    flag = raw["risk_flags"][0]
    assert "gemini-4-neon:503" in flag
    assert "gemini-helium:429" in flag



