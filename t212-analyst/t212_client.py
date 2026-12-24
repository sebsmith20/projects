"""Trading 212 Public API v0 client with strict per-endpoint rate limiting."""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from typing import Any

import requests
from requests.auth import HTTPBasicAuth

logger = logging.getLogger(__name__)


class Trading212Error(RuntimeError):
    """Base error for Trading 212 API failures."""


class OrderUncertainError(Trading212Error):
    """Raised when an order POST times out or drops; NEVER blindly retry."""


class RateLimitError(Trading212Error):
    """Raised when Trading 212 explicitly rejects a request with HTTP 429 (TooManyRequests)."""


class EndpointRateLimiter:
    """Thread-safe minimum-interval rate limiter per endpoint bucket."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_call: dict[str, float] = {}

    def wait(self, bucket: str, min_interval_sec: float) -> None:
        with self._lock:
            now = time.monotonic()
            last = self._last_call.get(bucket)
            if last is not None:
                elapsed = now - last
                if elapsed < min_interval_sec:
                    sleep_for = min_interval_sec - elapsed
                    logger.debug("Rate limiter sleeping %.2fs for bucket=%s", sleep_for, bucket)
                    time.sleep(sleep_for)
            self._last_call[bucket] = time.monotonic()


class Trading212Client:
    """Client for Trading 212 Public API (demo or live) using HTTP Basic Auth."""

    RATE_LIMITS_SEC = {
        "positions": 1.0,       # max 1 req / 1s
        "account_cash": 5.0,    # max 1 req / 5s
        "orders_list": 5.0,     # max 1 req / 5s
        "orders_place": 2.0,    # conservative 1 req / 2s for market/limit orders
        "instruments": 50.0,    # max 1 req / 50s
    }

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        base_url: str = "https://demo.trading212.com/api/v0",
        timeout: float = 15.0,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key or not api_secret:
            raise ValueError("T212_API_KEY and T212_API_SECRET must be set.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.auth = HTTPBasicAuth(api_key, api_secret)
        self.session.headers.update(
            {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "t212-analyst/1.0",
            }
        )
        self._limiter = EndpointRateLimiter()
        self._instruments_cache: list[dict[str, Any]] | None = None
        self._instruments_fetched_at: float = 0.0

    def _get(self, path: str, bucket: str, max_retries: int = 3) -> Any:
        url = f"{self.base_url}{path}"
        min_interval = self.RATE_LIMITS_SEC.get(bucket, 1.0)

        for attempt in range(1, max_retries + 1):
            self._limiter.wait(bucket, min_interval)
            resp = self.session.get(url, timeout=self.timeout)
            if resp.status_code == 429:
                retry_after = float(resp.headers.get("Retry-After", min_interval * 2))
                logger.warning(
                    "429 Rate limited on GET %s (attempt %d/%d). Waiting %.1fs.",
                    path,
                    attempt,
                    max_retries,
                    retry_after,
                )
                time.sleep(retry_after)
                continue
            if not resp.ok:
                raise Trading212Error(
                    f"GET {path} failed ({resp.status_code}): {resp.text[:300]}"
                )
            return resp.json()

        raise Trading212Error(f"GET {path} exceeded {max_retries} retries due to rate limiting.")

    def get_positions(self) -> list[dict[str, Any]]:
        """Fetch all open positions (max 1 req/sec)."""
        data = self._get("/equity/positions", bucket="positions")
        return list(data) if isinstance(data, list) else []

    def get_account_cash(self) -> dict[str, Any]:
        """Fetch account cash balances (max 1 req/5s)."""
        data = self._get("/equity/account/cash", bucket="account_cash")
        return dict(data) if isinstance(data, dict) else {}

    def get_open_orders(self) -> list[dict[str, Any]]:
        """Fetch currently active/pending orders (max 1 req/5s)."""
        data = self._get("/equity/orders", bucket="orders_list")
        return list(data) if isinstance(data, list) else []

    def get_instruments(self, max_age_sec: float = 21600.0) -> list[dict[str, Any]]:
        """Fetch tradable instruments metadata (cached in memory, max 1 req/50s)."""
        now = time.monotonic()
        if (
            self._instruments_cache is not None
            and (now - self._instruments_fetched_at) < max_age_sec
        ):
            return self._instruments_cache
        data = self._get("/equity/metadata/instruments", bucket="instruments")
        instruments = list(data) if isinstance(data, list) else []
        if instruments:
            self._instruments_cache = instruments
            self._instruments_fetched_at = now
        return instruments

    def resolve_ticker(self, ticker: str, yahoo_symbol: str | None = None) -> str:
        """Validate a Trading 212 ticker against /equity/metadata/instruments and auto-resolve mismatches."""
        if not ticker:
            return ticker
        try:
            instruments = self.get_instruments()
        except Trading212Error as exc:
            logger.debug("Could not fetch instruments for ticker resolution (%s).", exc)
            return ticker
        if not instruments:
            return ticker

        exact = {str(i.get("ticker", "")) for i in instruments}
        if ticker in exact:
            return ticker

        ys = str(yahoo_symbol or "").strip()
        is_lse = ticker.endswith("_L_EQ") or ys.upper().endswith(".L")
        is_us = ticker.endswith("_US_EQ") or (bool(ys) and "." not in ys)
        base = (ys.split(".")[0] if ys else ticker.split("_")[0]).upper().rstrip(".")

        candidates: list[tuple[int, str]] = []
        for inst in instruments:
            iticker = str(inst.get("ticker") or "")
            if not iticker:
                continue
            short = str(inst.get("shortName") or "").upper().rstrip(".")
            ccy = str(inst.get("currencyCode") or "").upper()
            it_upper = iticker.upper()

            if short == base or it_upper.startswith(f"{base}_") or it_upper.startswith(f"{base}L_"):
                score = 0
                if short == base:
                    score += 10
                if is_lse and (iticker.endswith("l_EQ") or "_L_" in it_upper or ccy in {"GBP", "GBX"}):
                    score += 5
                elif is_us and (iticker.endswith("_US_EQ") or ccy == "USD"):
                    score += 5
                candidates.append((score, iticker))

        if not candidates:
            return ticker
        candidates.sort(key=lambda x: x[0], reverse=True)
        resolved = candidates[0][1]
        if resolved != ticker:
            logger.info("Resolved Trading 212 ticker %s -> %s", ticker, resolved)
        return resolved

    def get_instrument(self, ticker: str) -> dict[str, Any] | None:
        """Return cached instrument metadata dict for an exact Trading 212 ticker."""
        if not ticker:
            return None
        try:
            instruments = self.get_instruments()
        except Trading212Error:
            return None
        for inst in instruments:
            if str(inst.get("ticker") or "") == ticker:
                return inst
        return None

    @staticmethod
    def _truncate_signed(value: float, decimals: int) -> float:
        sign = -1.0 if value < 0 else 1.0
        abs_val = abs(float(value))
        if decimals <= 0:
            return sign * float(math.floor(abs_val + 1e-9))
        factor = 10 ** decimals
        truncated = math.floor(abs_val * factor + 1e-9) / factor
        return round(sign * truncated, decimals)

    def normalize_quantity(self, ticker: str, signed_quantity: float) -> float:
        """Normalize order quantity to the instrument's allowed decimal precision (max 4)."""
        max_decimals = 4
        min_qty = 0.0
        inst = self.get_instrument(ticker)
        if inst:
            raw_min = inst.get("minTradeQuantity")
            if raw_min is not None:
                try:
                    min_qty = float(raw_min)
                    if min_qty >= 1.0:
                        max_decimals = 0
                    elif min_qty > 0:
                        s = f"{min_qty:.8f}".rstrip("0")
                        if "." in s:
                            max_decimals = min(4, len(s.split(".", 1)[1]))
                except (TypeError, ValueError):
                    pass

        qty = self._truncate_signed(signed_quantity, max_decimals)
        if min_qty > 0 and abs(qty) < min_qty:
            raise ValueError(
                f"Order quantity {abs(signed_quantity)} for {ticker} is below Trading 212's "
                f"minimum tradable quantity ({min_qty})."
            )
        if qty == 0:
            raise ValueError(
                f"Order quantity {signed_quantity} rounded to 0 at {max_decimals} decimal place(s) for {ticker}."
            )
        return qty

    @staticmethod
    def _parse_rate_limit_wait(resp: requests.Response, default_wait: float) -> float:
        """Compute sleep duration from Retry-After or Trading 212's x-ratelimit-reset epoch header."""
        headers = getattr(resp, "headers", None) or {}
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if retry_after is not None:
            try:
                val = float(retry_after)
                if val > 0:
                    return max(1.0, min(val, 15.0))
            except (TypeError, ValueError):
                pass
        reset_raw = headers.get("x-ratelimit-reset") or headers.get("X-RateLimit-Reset")
        if reset_raw is not None:
            try:
                delta = float(reset_raw) - time.time() + 0.5
                if delta > 0:
                    return max(1.0, min(delta, 15.0))
            except (TypeError, ValueError):
                pass
        return max(1.0, min(default_wait, 15.0))

    def _post_order(
        self, path: str, payload: dict[str, Any], max_429_retries: int = 3
    ) -> dict[str, Any]:
        """Submit an order POST.

        NEVER retries on network timeout/connection errors (raises OrderUncertainError to
        prevent duplicate orders). Safely retries on HTTP 429 (TooManyRequests) because
        Trading 212 explicitly rejected the request pre-execution.
        """
        url = f"{self.base_url}{path}"
        last_err = ""
        for attempt in range(1, max_429_retries + 1):
            self._limiter.wait("orders_place", self.RATE_LIMITS_SEC["orders_place"])
            try:
                resp = self.session.post(url, json=payload, timeout=self.timeout)
            except (requests.Timeout, requests.ConnectionError) as exc:
                raise OrderUncertainError(
                    f"Network error/timeout submitting order to {path}: {exc}. "
                    "Do NOT auto-retry; check open orders in Trading 212 before re-submitting."
                ) from exc

            if resp.status_code == 429:
                last_err = f"POST {path} rejected (429): {resp.text[:400]}"
                if attempt < max_429_retries:
                    wait_sec = self._parse_rate_limit_wait(resp, default_wait=2.0 * attempt)
                    logger.warning(
                        "429 Rate limited on POST %s (attempt %d/%d). Waiting %.1fs before safe retry.",
                        path,
                        attempt,
                        max_429_retries,
                        wait_sec,
                    )
                    time.sleep(wait_sec)
                    continue
                raise RateLimitError(last_err)

            if not resp.ok:
                raise Trading212Error(
                    f"POST {path} rejected ({resp.status_code}): {resp.text[:400]}"
                )
            return dict(resp.json()) if resp.text else {}

        raise RateLimitError(last_err or f"POST {path} rejected (429): too many requests")

    def _submit_with_precision_fallback(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Submit order; if 400 quantity-precision-mismatch is returned, truncate to allowed decimals."""
        orig_qty = float(payload["quantity"])
        try:
            return self._post_order(path, payload)
        except Trading212Error as exc:
            err_str = str(exc)
            if "quantity-precision-mismatch" not in err_str:
                raise

            # Safe to retry ONLY because HTTP 400 explicitly confirms the order was rejected pre-execution
            m = re.search(r"invalid quantity precision\s+(\d+)", err_str)
            allowed_dec = int(m.group(1)) if m else 2
            candidates = [allowed_dec] + [d for d in (2, 1, 0) if d < allowed_dec]
            last_exc: Exception = exc
            for dec in dict.fromkeys(candidates):
                adj_qty = self._truncate_signed(orig_qty, dec)
                if adj_qty == 0 or adj_qty == payload["quantity"]:
                    continue
                payload = dict(payload, quantity=adj_qty)
                logger.info(
                    "Adjusting %s quantity precision to %d decimal(s): %s -> %s",
                    payload.get("ticker"),
                    dec,
                    orig_qty,
                    adj_qty,
                )
                try:
                    return self._post_order(path, payload)
                except Trading212Error as retry_exc:
                    last_exc = retry_exc
                    if "quantity-precision-mismatch" not in str(retry_exc):
                        raise
            raise last_exc

    def place_market_order(self, ticker: str, signed_quantity: float) -> dict[str, Any]:
        """Place a market order. Negative quantity = SELL, positive = BUY."""
        if signed_quantity == 0:
            raise ValueError("Order quantity cannot be zero.")
        qty = self.normalize_quantity(ticker, signed_quantity)
        payload = {
            "ticker": ticker,
            "quantity": qty,
        }
        logger.info("Submitting MARKET order: %s", payload)
        return self._submit_with_precision_fallback("/equity/orders/market", payload)

    def place_limit_order(
        self,
        ticker: str,
        signed_quantity: float,
        limit_price: float,
        time_validity: str = "DAY",
    ) -> dict[str, Any]:
        """Place a limit order. Negative quantity = SELL, positive = BUY."""
        if signed_quantity == 0:
            raise ValueError("Order quantity cannot be zero.")
        if limit_price <= 0:
            raise ValueError("Limit price must be positive.")
        qty = self.normalize_quantity(ticker, signed_quantity)
        payload = {
            "ticker": ticker,
            "quantity": qty,
            "limitPrice": round(float(limit_price), 2),
            "timeValidity": time_validity,
        }
        logger.info("Submitting LIMIT order: %s", payload)
        return self._submit_with_precision_fallback("/equity/orders/limit", payload)
