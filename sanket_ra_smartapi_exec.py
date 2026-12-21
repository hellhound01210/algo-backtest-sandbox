#!/usr/bin/env python3
"""
Sanket-RA: SEBI 2026-Compliant Angel One SmartAPI Execution Wrapper
Enforces single static IPv4 check, no MARKET/IOC orders, <10 OPS throttling,
Algo ID tagging, TELEGRAM_ID alerts, 2% daily kill-switch, and 15:05 IST exit.
"""

from __future__ import annotations

import argparse
import collections
import ipaddress
import json
import logging
import math
import os
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Deque, Dict, List, Optional, Protocol


IST = timezone(timedelta(hours=5, minutes=30))
NSE_TICK_SIZE = 0.05


def now_ist() -> datetime:
    return datetime.now(IST)


def round_to_nse_tick(price: float, tick: float = NSE_TICK_SIZE) -> float:
    return round(round(price / tick) * tick, 2)


class ComplianceViolationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExecutionConfig:
    capital: float = 500_000.0
    risk_per_trade_pct: float = 0.0075
    max_daily_loss_pct: float = 0.02
    max_trades_per_day: int = 4
    max_consecutive_losses: int = 2
    max_concurrent_positions: int = 3
    max_mis_leverage: float = 5.0
    max_ops_ceiling: int = 8
    marketable_limit_buffer_bps: float = 15.0
    emergency_flatten_buffer_bps: float = 40.0
    hard_exit_time: dt_time = dt_time(15, 5)
    algo_tag_prefix: str = "SANKETRA"
    mode: str = "paper"
    audit_log_path: str = "sanket_ra_audit.jsonl"
    ipv4_check_url: str = "https://api.ipify.org"


class SlidingWindowRateLimiter:
    def __init__(self, max_ops: int = 8, window_sec: float = 1.0) -> None:
        if max_ops <= 0 or max_ops >= 10:
            raise ValueError("max_ops must be in [1, 9] to stay below NSE's 10 OPS ceiling.")
        self.max_ops = max_ops
        self.window_sec = window_sec
        self._timestamps: Deque[float] = collections.deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        slept = 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= self.window_sec:
                    self._timestamps.popleft()
                if len(self._timestamps) < self.max_ops:
                    self._timestamps.append(now)
                    return slept
                wait_for = self.window_sec - (now - self._timestamps[0]) + 0.005
            time.sleep(max(wait_for, 0.005))
            slept += max(wait_for, 0.005)


class TelegramNotifier:
    def __init__(self, enabled: bool = True) -> None:
        self.bot_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat_id = os.getenv("TELEGRAM_ID", "").strip()
        self.enabled = enabled and bool(self.bot_token and self.chat_id)
        self.sent_history: List[str] = []

    def send(self, message: str) -> bool:
        stamped = f"[Sanket-RA {now_ist().strftime('%H:%M:%S IST')}] {message}"
        self.sent_history.append(stamped)
        if not self.enabled:
            logging.info("TELEGRAM (dry/unconfigured): %s", stamped)
            return False
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = json.dumps({"chat_id": self.chat_id, "text": stamped}).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except urllib.error.URLError as exc:
            logging.warning("Telegram delivery failed: %s", exc)
            return False


def verify_static_ipv4(expected_ipv4: str, check_url: str = "https://api.ipify.org") -> str:
    try:
        expected_addr = ipaddress.IPv4Address(expected_ipv4.strip())
    except ipaddress.AddressValueError as exc:
        raise ComplianceViolationError(f"Invalid IPv4: '{expected_ipv4}'.") from exc
    try:
        with urllib.request.urlopen(check_url, timeout=6) as resp:
            live_ip = resp.read().decode("utf-8").strip()
    except Exception as exc:
        raise ComplianceViolationError(f"Unable to verify outbound IPv4: {exc}") from exc
    if live_ip != str(expected_addr):
        raise ComplianceViolationError(f"IPv4 mismatch: outbound={live_ip}, registered={expected_addr}.")
    return live_ip


class BrokerClientProtocol(Protocol):
    def place_order(self, params: Dict[str, object]) -> str: ...
    def modify_order(self, params: Dict[str, object]) -> str: ...
    def cancel_order(self, order_id: str, variety: str = "NORMAL") -> str: ...
    def get_positions(self) -> List[Dict[str, object]]: ...
    def get_order_book(self) -> List[Dict[str, object]]: ...


class AngelOneSmartAPIAdapter:
    def __init__(self) -> None:
        import pyotp  # type: ignore
        from SmartApi import SmartConnect  # type: ignore

        self.client = SmartConnect(api_key=os.environ["SMARTAPI_API_KEY"])
        totp = pyotp.TOTP(os.environ["SMARTAPI_TOTP_SECRET"]).now()
        session = self.client.generateSession(os.environ["SMARTAPI_CLIENT_CODE"], os.environ["SMARTAPI_PIN"], totp)
        if not session or not session.get("status"):
            raise RuntimeError(f"SmartAPI TOTP login failed: {session}")
        self.login_date = now_ist().date()

    def _assert_fresh_session(self) -> None:
        if now_ist().date() != self.login_date:
            raise ComplianceViolationError("SmartAPI token expired at 00:00 IST; re-authenticate.")

    def place_order(self, params: Dict[str, object]) -> str:
        self._assert_fresh_session()
        return str(self.client.placeOrder(params))

    def modify_order(self, params: Dict[str, object]) -> str:
        self._assert_fresh_session()
        return str(self.client.modifyOrder(params))

    def cancel_order(self, order_id: str, variety: str = "NORMAL") -> str:
        self._assert_fresh_session()
        return str(self.client.cancelOrder(order_id, variety))

    def get_positions(self) -> List[Dict[str, object]]:
        self._assert_fresh_session()
        return list((self.client.position() or {}).get("data") or [])

    def get_order_book(self) -> List[Dict[str, object]]:
        self._assert_fresh_session()
        return list((self.client.orderBook() or {}).get("data") or [])


class PaperBrokerAdapter:
    def __init__(self) -> None:
        self._seq = 1000
        self.orders: List[Dict[str, object]] = []
        self.positions: Dict[str, Dict[str, object]] = {}

    def place_order(self, params: Dict[str, object]) -> str:
        self._seq += 1
        oid = f"PAPER-{self._seq}"
        self.orders.append({**params, "orderid": oid, "orderstatus": "complete"})
        sym = str(params["tradingsymbol"])
        qty, px = int(params["quantity"]), float(params["price"])
        signed = qty if params["transactiontype"] == "BUY" else -qty
        pos = self.positions.get(sym, {"tradingsymbol": sym, "symboltoken": params["symboltoken"], "netqty": 0, "ltp": px, "unrealised": 0.0})
        pos["netqty"], pos["ltp"] = int(pos["netqty"]) + signed, px
        self.positions[sym] = pos
        return oid

    def modify_order(self, params: Dict[str, object]) -> str:
        return str(params.get("orderid", "PAPER-MOD"))

    def cancel_order(self, order_id: str, variety: str = "NORMAL") -> str:
        return order_id

    def get_positions(self) -> List[Dict[str, object]]:
        return [p for p in self.positions.values() if int(p["netqty"]) != 0]

    def get_order_book(self) -> List[Dict[str, object]]:
        return list(self.orders)


@dataclass
class OrderIntent:
    symbol: str
    symbol_token: str
    side: str
    quantity: int
    ltp: float
    order_type: str = "LIMIT"
    limit_price: Optional[float] = None
    trigger_price: float = 0.0
    duration: str = "DAY"
    product_type: str = "INTRADAY"
    variety: str = "NORMAL"
    reason: str = "ENTRY"


class SanketRASmartAPIExecutor:
    PROHIBITED_ORDER_TYPES = {"MARKET", "STOPLOSS_MARKET"}
    PROHIBITED_DURATIONS = {"IOC"}

    def __init__(self, cfg: ExecutionConfig, broker: BrokerClientProtocol, notifier: Optional[TelegramNotifier] = None) -> None:
        self.cfg = cfg
        self.broker = broker
        self.notifier = notifier or TelegramNotifier(enabled=(cfg.mode == "live"))
        self.limiter = SlidingWindowRateLimiter(max_ops=cfg.max_ops_ceiling, window_sec=1.0)
        raw_id = os.getenv("SMARTAPI_ALGO_ID", cfg.algo_tag_prefix).strip().upper()
        self.algo_tag = ("".join(ch for ch in raw_id if ch.isalnum() or ch in ("_", "-")) or "SANKETRA")[:20]
        self.kill_switch_active = False
        self.kill_reason = ""
        self.trades_today = 0
        self.consecutive_losses = 0
        self.day_realized_pnl = 0.0
        self.audit_path = Path(cfg.audit_log_path)

    def _audit(self, event: str, data: Dict[str, object]) -> None:
        rec = {"ts_ist": now_ist().isoformat(), "mode": self.cfg.mode, "algo_tag": self.algo_tag, "event": event, "data": data}
        with self.audit_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def _validate_sebi_order_rules(self, intent: OrderIntent) -> None:
        if intent.order_type.upper().strip() in self.PROHIBITED_ORDER_TYPES:
            raise ComplianceViolationError("MARKET orders are prohibited for retail algos (SEBI Apr 2026).")
        if intent.duration.upper().strip() in self.PROHIBITED_DURATIONS:
            raise ComplianceViolationError("IOC duration is prohibited for retail algos (SEBI Apr 2026).")
        if intent.quantity <= 0:
            raise ValueError("Order quantity must be positive.")

    def _compute_marketable_limit(self, side: str, ltp: float, buffer_bps: float) -> float:
        mult = 1.0 + (buffer_bps / 10_000.0) if side == "BUY" else 1.0 - (buffer_bps / 10_000.0)
        return round_to_nse_tick(max(NSE_TICK_SIZE, ltp * mult))

    def calculate_position_qty(self, entry_price: float, stop_price: float, used_notional: float = 0.0) -> int:
        risk_dist = abs(entry_price - stop_price)
        if risk_dist <= 0 or entry_price <= 0:
            return 0
        qty_by_risk = int(math.floor((self.cfg.capital * self.cfg.risk_per_trade_pct) / risk_dist))
        qty_by_margin = int(math.floor(max(0.0, self.cfg.capital * self.cfg.max_mis_leverage - used_notional) / entry_price))
        return max(0, min(qty_by_risk, qty_by_margin))

    def submit_order(self, intent: OrderIntent, bypass_kill_switch: bool = False) -> str:
        if self.kill_switch_active and not bypass_kill_switch:
            raise ComplianceViolationError(f"Order blocked: kill-switch active ({self.kill_reason}).")
        if not bypass_kill_switch:
            if self.trades_today >= self.cfg.max_trades_per_day:
                raise ComplianceViolationError("Daily max trade cap reached.")
            if self.consecutive_losses >= self.cfg.max_consecutive_losses:
                raise ComplianceViolationError("Consecutive loss limit reached.")
        self._validate_sebi_order_rules(intent)
        buf_bps = self.cfg.emergency_flatten_buffer_bps if bypass_kill_switch else self.cfg.marketable_limit_buffer_bps
        limit_px = round_to_nse_tick(intent.limit_price) if intent.limit_price is not None else self._compute_marketable_limit(intent.side.upper(), intent.ltp, buf_bps)
        payload: Dict[str, object] = {
            "variety": intent.variety, "tradingsymbol": intent.symbol, "symboltoken": str(intent.symbol_token),
            "transactiontype": intent.side.upper(), "exchange": "NSE", "ordertype": intent.order_type.upper(),
            "producttype": intent.product_type, "duration": intent.duration.upper(),
            "price": str(limit_px), "triggerprice": str(round_to_nse_tick(intent.trigger_price)) if intent.trigger_price > 0 else "0",
            "quantity": str(intent.quantity), "ordertag": self.algo_tag,
        }
        slept = self.limiter.acquire()
        order_id = self.broker.place_order(payload)
        self._audit("ORDER_PLACED", {"order_id": order_id, "reason": intent.reason, "throttled_sec": round(slept, 4), "payload": payload})
        self.notifier.send(f"{intent.reason}: {intent.side.upper()} {intent.quantity} {intent.symbol} @ LIMIT Rs {limit_px:.2f} (ID: {order_id})")
        return order_id

    def check_risk_and_kill_switch(self, current_time: Optional[dt_time] = None) -> bool:
        if self.kill_switch_active:
            return True
        positions = self.broker.get_positions()
        total_pnl = self.day_realized_pnl + sum(float(p.get("unrealised", 0.0) or 0.0) for p in positions)
        max_loss_rupees = -(self.cfg.capital * self.cfg.max_daily_loss_pct)
        t_now = current_time or now_ist().time()
        reason = ""
        if total_pnl <= max_loss_rupees:
            reason = f"DAILY_LOSS_KILL_SWITCH (PnL Rs {total_pnl:,.2f} <= Rs {max_loss_rupees:,.2f})"
        elif self.consecutive_losses >= self.cfg.max_consecutive_losses:
            reason = f"CONSECUTIVE_LOSS_LIMIT ({self.consecutive_losses} losses)"
        elif t_now >= self.cfg.hard_exit_time:
            reason = f"HARD_EOD_SQUAREOFF ({t_now.strftime('%H:%M')} IST)"
        if reason:
            self.trigger_emergency_flatten(reason)
            return True
        return False

    def trigger_emergency_flatten(self, reason: str) -> None:
        self.kill_switch_active, self.kill_reason = True, reason
        self._audit("KILL_SWITCH_TRIGGERED", {"reason": reason})
        self.notifier.send(f"KILL-SWITCH ARMED: {reason}. Cancelling open orders and flattening.")
        for ord_rec in self.broker.get_order_book():
            if str(ord_rec.get("orderstatus", "")).lower() in {"open", "trigger pending", "after market order req received"}:
                self.limiter.acquire()
                self.broker.cancel_order(str(ord_rec["orderid"]), str(ord_rec.get("variety", "NORMAL")))
        for pos in self.broker.get_positions():
            net_qty = int(pos.get("netqty", 0) or 0)
            if net_qty == 0:
                continue
            ltp = float(pos.get("ltp", 0.0) or 0.0)
            if ltp <= 0:
                self.notifier.send(f"MANUAL ACTION NEEDED: Missing LTP for {pos.get('tradingsymbol')}")
                continue
            self.submit_order(OrderIntent(
                symbol=str(pos["tradingsymbol"]), symbol_token=str(pos["symboltoken"]),
                side="SELL" if net_qty > 0 else "BUY", quantity=abs(net_qty), ltp=ltp,
                order_type="LIMIT", duration="DAY", reason="KILL_FLATTEN",
            ), bypass_kill_switch=True)


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="sanket_exec_test_") as tmp:
        cfg = ExecutionConfig(capital=500_000.0, mode="paper", max_ops_ceiling=8, audit_log_path=str(Path(tmp) / "audit.jsonl"))
        broker, notifier = PaperBrokerAdapter(), TelegramNotifier(enabled=False)
        ex = SanketRASmartAPIExecutor(cfg, broker, notifier)
        for bad in ({"order_type": "MARKET"}, {"duration": "IOC"}):
            try:
                ex.submit_order(OrderIntent(symbol="RELIANCE-EQ", symbol_token="2885", side="BUY", quantity=10, ltp=1500.0, **bad))
                raise AssertionError(f"Expected violation for {bad}")
            except ComplianceViolationError:
                pass
        qty = ex.calculate_position_qty(1500.0, 1491.0)
        ex.submit_order(OrderIntent(symbol="RELIANCE-EQ", symbol_token="2885", side="BUY", quantity=qty, ltp=1500.0))
        broker.positions["RELIANCE-EQ"]["unrealised"] = -10_500.0
        assert ex.check_risk_and_kill_switch(current_time=dt_time(10, 30)) and len(broker.get_positions()) == 0
        print("SELF-TEST PASSED.")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description="Sanket-RA SEBI 2026 Angel One SmartAPI Execution Wrapper")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--mode", choices=["paper", "live"], default="paper")
    p.add_argument("--confirm-live", action="store_true")
    p.add_argument("--capital", type=float, default=500_000.0)
    args = p.parse_args()
    if args.self_test:
        run_self_test()
        return
    if args.mode == "live":
        if not args.confirm_live:
            raise SystemExit("Pass --confirm-live alongside --mode live.")
        verify_static_ipv4(os.environ.get("SMARTAPI_STATIC_IPV4", ""))
        broker: BrokerClientProtocol = AngelOneSmartAPIAdapter()
    else:
        broker = PaperBrokerAdapter()
    cfg = ExecutionConfig(capital=args.capital, mode=args.mode)
    notifier = TelegramNotifier(enabled=(args.mode == "live"))
    executor = SanketRASmartAPIExecutor(cfg, broker, notifier)
    notifier.send(f"Executor armed in {args.mode.upper()} mode | Capital Rs {cfg.capital:,.0f} | AlgoTag {executor.algo_tag}")


if __name__ == "__main__":
    main()
