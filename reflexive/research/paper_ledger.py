"""Durable paper-only fill, cash and long-position accounting.

This is a local OFFLINE simulation ledger; never submit orders to brokers.
It rejects ambiguous cash, oversells and duplicate fills, and records sell
proceeds as UNSETTLED until an explicit timestamped settlement event.
The caller must independently authenticate the source of fill observations.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path


def _utc(when: str) -> datetime:
    value = datetime.fromisoformat(str(when))
    if value.tzinfo is None:
        raise ValueError("event timestamp needs explicit timezone")
    return value.astimezone(UTC)


def _valid_positive(value) -> float:
    # Python bool is a subclass of int, and float("1") hides a schema
    # error. Do not silently interpret a JSON flag/string as shares/cash.
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError("invalid strictly positive ledger amount")
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("invalid strictly positive ledger amount")
    return number


def _genesis_digest(cash: float, positions: dict[str, float]) -> str:
    payload = {"cash_hex": cash.hex(), "positions_hex": {
        symbol: qty.hex() for symbol, qty in sorted(positions.items())
    }}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PaperStageDenied(PermissionError):
    """Stable, machine-readable refusal from atomic approved PAPER staging."""

    def __init__(self, reason_code: str, details: list[str] | None = None):
        super().__init__(reason_code)
        self.reason_codes = [reason_code, *(details or [])]


_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_account (
    id INTEGER PRIMARY KEY CHECK(id=1),
    cash REAL NOT NULL,
    reserved_cash REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS paper_positions (
    symbol TEXT PRIMARY KEY,
    quantity REAL NOT NULL CHECK(quantity >= 0)
);
-- Locally hashed genesis is NOT externally authenticated custody.
CREATE TABLE IF NOT EXISTS paper_genesis (
    id INTEGER PRIMARY KEY CHECK(id=1),
    opening_cash REAL NOT NULL,
    book_sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_genesis_positions (
    symbol TEXT PRIMARY KEY,
    quantity REAL NOT NULL CHECK(quantity >= 0)
);
CREATE TABLE IF NOT EXISTS paper_orders (
    order_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL CHECK(side IN ('BUY','SELL')),
    quantity REAL NOT NULL,
    limit_price REAL NOT NULL,
    commission_bps REAL NOT NULL,
    submitted_at TEXT NOT NULL,
    approval_nonce TEXT,
    filled_quantity REAL NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'OPEN',
    cancelled_at TEXT
);
CREATE TABLE IF NOT EXISTS paper_fills (
    fill_id TEXT PRIMARY KEY,
    order_id TEXT NOT NULL,
    quantity REAL NOT NULL,
    price REAL NOT NULL,
    commission REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS paper_settlements (
    fill_id TEXT PRIMARY KEY,
    amount REAL NOT NULL,
    settles_at TEXT NOT NULL,
    settled INTEGER NOT NULL DEFAULT 0,
    settled_at TEXT
);
-- An explicitly declared chronological event time is necessary to avoid
-- funding a new historical decision with cash obtained from the future.
-- This is a local SIMULATION clock, not a trusted broker/source receipt.
CREATE TABLE IF NOT EXISTS paper_event_clock (
    id INTEGER PRIMARY KEY CHECK(id=1),
    latest_event_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS staged_paper_approvals (
    nonce TEXT PRIMARY KEY,
    signature TEXT NOT NULL,
    decision_sha256 TEXT NOT NULL,
    staged_at TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    order_ids TEXT NOT NULL
);
"""


class PaperLedger:
    """Transactional offline ledger with SQLite-serializable reservations."""

    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        # Old paper-ledger rows have no order submission timestamp. They
        # cannot be safely replayed: refuse a silent timestamp backfill.
        columns = {row[1] for row in self.conn.execute(
            "PRAGMA table_info(paper_orders)")}
        if "submitted_at" not in columns:
            old_count = self.conn.execute(
                "SELECT COUNT(*) FROM paper_orders").fetchone()[0]
            if old_count:
                self.conn.close()
                raise ValueError(
                    "legacy paper orders lack submission times; quarantine and replay")
            self.conn.execute(
                "ALTER TABLE paper_orders ADD COLUMN submitted_at TEXT "
                "NOT NULL DEFAULT ''")
        if "approval_nonce" not in columns:
            self.conn.execute(
                "ALTER TABLE paper_orders ADD COLUMN approval_nonce TEXT")
        # Absence of a terminal event timestamp cannot be repaired by using
        # the current clock or the promised settlement due date. Quarantine
        # populated old terminal rows rather than inventing provenance.
        if "cancelled_at" not in columns:
            if self.conn.execute(
                    "SELECT 1 FROM paper_orders WHERE state='CANCELLED' LIMIT 1"
                    ).fetchone():
                self.conn.close()
                raise ValueError(
                    "legacy cancelled paper orders lack cancellation times; "
                    "quarantine and replay")
            self.conn.execute(
                "ALTER TABLE paper_orders ADD COLUMN cancelled_at TEXT")
        settlement_columns = {row[1] for row in self.conn.execute(
            "PRAGMA table_info(paper_settlements)")}
        if "settled_at" not in settlement_columns:
            if self.conn.execute(
                    "SELECT 1 FROM paper_settlements WHERE settled=1 LIMIT 1"
                    ).fetchone():
                self.conn.close()
                raise ValueError(
                    "legacy settled paper receivables lack completion times; "
                    "quarantine and replay")
            self.conn.execute(
                "ALTER TABLE paper_settlements ADD COLUMN settled_at TEXT")
        self.conn.commit()
        # A previously populated account cannot be certified by inferring an
        # opening balance from mutable current cash/positions. Quarantine.
        if (self.conn.execute("SELECT 1 FROM paper_account WHERE id=1").fetchone()
                and not self.conn.execute(
                    "SELECT 1 FROM paper_genesis WHERE id=1").fetchone()):
            self.conn.close()
            raise ValueError(
                "legacy paper account lacks original genesis; quarantine and replay")
        # A pre-clock populated ledger does not contain the historical
        # *actual* cancellation/settlement event times needed to certify
        # chronological accounting. Refuse any synthetic reconstruction.
        has_clock = self.conn.execute(
            "SELECT 1 FROM paper_event_clock WHERE id=1").fetchone()
        if has_clock is None and any(self.conn.execute(
                f"SELECT 1 FROM {name} LIMIT 1").fetchone()
                for name in ("paper_orders", "paper_fills",
                             "paper_settlements", "staged_paper_approvals")):
            self.conn.close()
            raise ValueError(
                "legacy paper event history lacks event clock; quarantine and replay")

    def _advance_clock(self, event_at: datetime) -> None:
        """Must be called inside BEGIN IMMEDIATE for every state mutation."""
        row = self.conn.execute(
            "SELECT latest_event_at FROM paper_event_clock WHERE id=1"
        ).fetchone()
        if row is not None:
            prior = _utc(row["latest_event_at"])
            if event_at < prior:
                raise ValueError("paper ledger event clock moved backward")
            self.conn.execute(
                "UPDATE paper_event_clock SET latest_event_at=? WHERE id=1",
                (event_at.isoformat(),))
        else:
            self.conn.execute(
                "INSERT INTO paper_event_clock(id,latest_event_at) VALUES(1,?)",
                (event_at.isoformat(),))

    @contextmanager
    def _tx(self):
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            yield
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise

    def initialize(self, *, cash: float, positions: dict[str, float] | None = None) -> None:
        amount = _valid_positive(cash)
        holding = {} if positions is None else positions
        if not isinstance(holding, dict) or any(
            not isinstance(symbol, str) or not symbol or symbol == "CASH"
            or not isinstance(qty, (int, float)) or isinstance(qty, bool)
            or not math.isfinite(float(qty)) or float(qty) < 0
            for symbol, qty in holding.items()
        ):
            raise ValueError("invalid initial long-only portfolio")
        with self._tx():
            if self.conn.execute("SELECT 1 FROM paper_account WHERE id=1").fetchone():
                raise ValueError("paper account is already initialized")
            self.conn.execute(
                "INSERT INTO paper_account(id,cash,reserved_cash) VALUES (1,?,0)", (amount,))
            opening = {symbol: float(qty) for symbol, qty in holding.items()}
            digest = _genesis_digest(amount, opening)
            self.conn.execute(
                "INSERT INTO paper_genesis(id,opening_cash,book_sha256) "
                "VALUES(1,?,?)", (amount, digest))
            for symbol, qty in opening.items():
                self.conn.execute(
                    "INSERT INTO paper_positions(symbol,quantity) VALUES(?,?)",
                    (symbol, qty))
                self.conn.execute(
                    "INSERT INTO paper_genesis_positions(symbol,quantity) "
                    "VALUES(?,?)", (symbol, qty))

    def _expected_buy_reservation(self) -> float:
        """Rebuild cash commitments from validated OPEN BUY order intents."""
        order_rows = self.conn.execute(
            "SELECT quantity,filled_quantity,limit_price,commission_bps "
            "FROM paper_orders WHERE side='BUY' AND state='OPEN'").fetchall()
        obligations = []
        for row in order_rows:
            qty, filled, price, fee = (
                float(row["quantity"]), float(row["filled_quantity"]),
                float(row["limit_price"]), float(row["commission_bps"]))
            if (not all(math.isfinite(v) for v in (qty, filled, price, fee))
                    or qty <= 0 or filled < 0 or filled >= qty
                    or price <= 0 or not 0 <= fee <= 1000):
                raise ValueError("invalid open paper buy commitment")
            amount = (qty - filled) * price * (1 + fee / 10000)
            if not math.isfinite(amount) or amount <= 0:
                raise ValueError("paper buy reservation overflow or underflow")
            obligations.append(amount)
        try:
            expected = math.fsum(obligations)
        except OverflowError as exc:
            raise ValueError("paper buy reservation overflow") from exc
        if not math.isfinite(expected):
            raise ValueError("paper buy reservation overflow")
        return expected

    def _sync_buy_reservation_in_tx(self) -> None:
        """After an authorized mutation, derive exact zero from zero open buys.

        Pre-mutation _account() must already validate existing reservations.
        Never round or clamp an independently inconsistent source balance.
        """
        expected = self._expected_buy_reservation()
        self.conn.execute(
            "UPDATE paper_account SET reserved_cash=? WHERE id=1",
            (expected,))
        self._account()

    def _verify_fills_and_settlements(self) -> None:
        """Reconcile the recorded paper order/fill/settlement history.

        This is a local integrity assertion, NOT a broker confirmation or
        immutable/WORM audit. Inspect every row, including closed orders:
        a missing or forged historical fill must not disappear from replay.
        """
        orders = {}
        recorded_events: list[datetime] = []
        for order in self.conn.execute("SELECT * FROM paper_orders"):
            try:
                oid = order["order_id"]
                symbol = order["symbol"]
                side = order["side"]
                state = order["state"]
                quantity = float(order["quantity"])
                filled = float(order["filled_quantity"])
                limit = float(order["limit_price"])
                fee_bps = float(order["commission_bps"])
                submitted = order["submitted_at"]
                cancellation = order["cancelled_at"]
                submitted_time = _utc(submitted)
                if state == "CANCELLED":
                    if (not isinstance(cancellation, str)
                            or _utc(cancellation).isoformat() != cancellation
                            or _utc(cancellation) < submitted_time):
                        raise ValueError("cancelled order missing valid event time")
                elif cancellation is not None:
                    raise ValueError("uncancelled order has cancellation time")
                if (not isinstance(oid, str) or not oid
                        or not isinstance(symbol, str) or not symbol
                        or symbol == "CASH" or side not in ("BUY", "SELL")
                        or state not in ("OPEN", "FILLED", "CANCELLED")
                        or not all(math.isfinite(x) for x in (
                            quantity, filled, limit, fee_bps))
                        or quantity <= 0 or limit <= 0 or not 0 <= fee_bps <= 1000
                        or not 0 <= filled <= quantity
                        or (state == "FILLED") != (filled == quantity)
                        or (state == "OPEN" and filled == quantity)
                        or submitted_time.isoformat() != submitted):
                    raise ValueError("invalid paper order and fill state")
                recorded_events.append(submitted_time)
                if state == "CANCELLED":
                    recorded_events.append(_utc(cancellation))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("invalid paper order and fill state") from exc
            orders[oid] = order

        quantity_by_order: dict[str, list[float]] = {
            order_id: [] for order_id in orders
        }
        fill_rows = {}
        for fill in self.conn.execute("SELECT * FROM paper_fills"):
            try:
                fill_id = fill["fill_id"]
                oid = fill["order_id"]
                qty = float(fill["quantity"])
                px = float(fill["price"])
                fee = float(fill["commission"])
                recorded = fill["created_at"]
                recorded_time = _utc(recorded)
                order = orders[oid]
                side = order["side"]
                limit = float(order["limit_price"])
                if (not isinstance(fill_id, str) or not fill_id
                        or not all(math.isfinite(x) for x in (qty, px, fee))
                        or qty <= 0 or px <= 0 or fee < 0
                        or recorded_time.isoformat() != recorded
                        or recorded_time < _utc(order["submitted_at"])
                        or (order["state"] == "CANCELLED"
                            and recorded_time > _utc(order["cancelled_at"]))
                        or (side == "BUY" and px > limit)
                        or (side == "SELL" and px < limit)):
                    raise ValueError("paper fill identity or economics invalid")
                gross = qty * px
                expected_fee = gross * (float(order["commission_bps"]) / 10000)
                if (not math.isfinite(gross) or not math.isfinite(expected_fee)
                        or gross <= 0 or fee != expected_fee):
                    raise ValueError("paper fill fee or gross does not reconcile")
                quantity_by_order[oid].append(qty)
                fill_rows[fill_id] = fill
                recorded_events.append(recorded_time)
            except (TypeError, KeyError, ValueError, OverflowError) as exc:
                raise ValueError("paper fill history inconsistent or orphaned") from exc

        for oid, order in orders.items():
            try:
                total = math.fsum(quantity_by_order[oid])
            except OverflowError as exc:
                raise ValueError("paper fill aggregate overflow") from exc
            filled = float(order["filled_quantity"])
            if (not math.isfinite(total)
                    or not math.isclose(total, filled,
                                        rel_tol=2e-14, abs_tol=0.0)):
                raise ValueError("paper fill totals do not match order")

        settlement_rows = {}
        for settlement in self.conn.execute("SELECT * FROM paper_settlements"):
            try:
                fill_id = settlement["fill_id"]
                fill = fill_rows[fill_id]
                order = orders[fill["order_id"]]
                amount = float(settlement["amount"])
                settles = settlement["settles_at"]
                completed = settlement["settled"]
                completion_time = settlement["settled_at"]
                if completed == 1:
                    if (not isinstance(completion_time, str)
                            or _utc(completion_time).isoformat() != completion_time
                            or _utc(completion_time) < _utc(settles)):
                        raise ValueError("settlement missing actual completion time")
                elif completion_time is not None:
                    raise ValueError("unsettled receipt has completion time")
                if (order["side"] != "SELL"
                        or type(completed) is not int or completed not in (0, 1)
                        or not math.isfinite(amount) or amount < 0
                        or _utc(settles).isoformat() != settles
                        or _utc(settles) < _utc(fill["created_at"])):
                    raise ValueError("invalid paper sell settlement")
                expected = float(fill["quantity"]) * float(fill["price"]) - float(
                    fill["commission"])
                if not math.isfinite(expected) or amount != expected:
                    raise ValueError("paper settlement amount differs from fill")
                settlement_rows[fill_id] = settlement
                if completed == 1:
                    recorded_events.append(_utc(completion_time))
            except (TypeError, KeyError, ValueError, OverflowError) as exc:
                raise ValueError("paper settlement history inconsistent") from exc

        for fill_id, fill in fill_rows.items():
            if (orders[fill["order_id"]]["side"] == "SELL"
                    and fill_id not in settlement_rows):
                raise ValueError("paper sell fill missing settlement receivable")

        # The mutable local watermark may not predate ANY persisted event.
        # A no-op settle has no separate event receipt, so this is a lower
        # bound check, not proof of immutable broker chronology.
        for row in self.conn.execute(
                "SELECT staged_at FROM staged_paper_approvals"):
            try:
                approval_at = _utc(row["staged_at"])
                if approval_at.isoformat() != row["staged_at"]:
                    raise ValueError("noncanonical approval event")
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError("invalid paper approval event time") from exc
            recorded_events.append(approval_at)
        clock = self.conn.execute(
            "SELECT latest_event_at FROM paper_event_clock WHERE id=1"
        ).fetchone()
        try:
            if clock is None:
                if recorded_events:
                    raise ValueError("paper event watermark missing")
            else:
                at = _utc(clock["latest_event_at"])
                if (at.isoformat() != clock["latest_event_at"]
                        or (recorded_events and at < max(recorded_events))):
                    raise ValueError("paper event watermark precedes history")
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("paper event clock inconsistent with history") from exc

    def _verify_reconstructed_book(self, cash: float) -> None:
        """Rebuild local paper cash and positions from the original book.

        This is not an independently attested external custody record.
        """
        genesis = self.conn.execute(
            "SELECT opening_cash,book_sha256 FROM paper_genesis WHERE id=1"
        ).fetchone()
        if genesis is None:
            raise ValueError("paper genesis missing; quarantine and replay")
        opening_cash = float(genesis["opening_cash"])
        opening: dict[str, float] = {}
        for row in self.conn.execute(
                "SELECT symbol,quantity FROM paper_genesis_positions"):
            symbol = row["symbol"]
            qty = float(row["quantity"])
            if (not isinstance(symbol, str) or not symbol or symbol == "CASH"
                    or not math.isfinite(qty) or qty < 0):
                raise ValueError("invalid paper genesis holdings")
            opening[symbol] = qty
        if (not math.isfinite(opening_cash) or opening_cash <= 0
                or not isinstance(genesis["book_sha256"], str)
                or genesis["book_sha256"] != _genesis_digest(opening_cash, opening)):
            raise ValueError("paper genesis digest or opening cash invalid")

        expected_positions = dict(opening)
        cash_changes = [opening_cash]
        cash_effects = 0
        # Fill rowids preserve local insertion order across same-time fills.
        for fill in self.conn.execute(
                "SELECT f.quantity,f.price,f.commission,o.symbol,o.side "
                "FROM paper_fills f JOIN paper_orders o "
                "ON o.order_id=f.order_id ORDER BY f.rowid"):
            symbol = fill["symbol"]
            qty = float(fill["quantity"])
            if fill["side"] == "BUY":
                expected_positions[symbol] = expected_positions.get(symbol, 0.0) + qty
                cash_changes.append(
                    -(qty * float(fill["price"]) + float(fill["commission"])))
                cash_effects += 1
            else:
                expected_positions[symbol] = expected_positions.get(symbol, 0.0) - qty
        for row in self.conn.execute(
                "SELECT amount FROM paper_settlements WHERE settled=1"):
            cash_changes.append(float(row["amount"]))
            cash_effects += 1
        try:
            expected_cash = math.fsum(cash_changes)
        except OverflowError as exc:
            raise ValueError("paper cash reconstruction overflow") from exc
        if not math.isfinite(expected_cash):
            raise ValueError("paper cash reconstruction overflow")
        # Existing binary64 simulation entails rounding. Bound accumulated
        # noise by event-count ULPs rather than fixed cents or NAV percentages.
        magnitude = max(max(abs(x) for x in cash_changes),
                        abs(cash), abs(expected_cash))
        tolerance = math.ulp(magnitude) * max(2, cash_effects + 1)
        if not math.isfinite(tolerance) or abs(cash - expected_cash) > tolerance:
            raise ValueError("paper cash does not reconcile to original genesis")

        actual_positions = {
            row["symbol"]: float(row["quantity"])
            for row in self.conn.execute("SELECT symbol,quantity FROM paper_positions")
        }
        if actual_positions != expected_positions:
            raise ValueError("paper positions do not reconcile to original genesis")

    def _account(self):
        account = self.conn.execute(
            "SELECT cash,reserved_cash FROM paper_account WHERE id=1").fetchone()
        if account is None:
            raise ValueError("paper account must be initialized first")
        self._verify_fills_and_settlements()
        cash = float(account["cash"])
        reserved = float(account["reserved_cash"])
        # SQLite accepts IEEE infinity in REAL columns. If an arithmetic
        # overflow or altered ledger row reaches this point, comparison with
        # infinite cash would otherwise authorize effectively unlimited buys.
        if (not math.isfinite(cash) or not math.isfinite(reserved)
                or cash < 0 or reserved < 0
                or reserved > cash):
            raise ValueError("nonfinite or unreconciled paper account cash")
        # The materialized reserved_cash field is NOT itself evidence of
        # commitments. Cross-check it with every still-open BUY, so a stale
        # counter or an altered ledger cannot spend previously reserved cash.
        expected = self._expected_buy_reservation()
        if (not math.isfinite(expected)
                or not math.isclose(reserved, expected,
                                    rel_tol=2e-14, abs_tol=0.0)):
            raise ValueError("paper open buy reservations do not reconcile")
        # An unrelated corrupted holding cannot be bypassed by placing an
        # order for a different symbol; inspect the whole materialized book.
        for position in self.conn.execute(
                "SELECT symbol,quantity FROM paper_positions"):
            symbol = position["symbol"]
            quantity = float(position["quantity"])
            if (not isinstance(symbol, str) or not symbol or symbol == "CASH"
                    or not math.isfinite(quantity) or quantity < 0):
                raise ValueError("nonfinite or negative paper position")
        self._verify_reconstructed_book(cash)
        # Reserve SELL inventory globally: an unrelated BUY cannot be
        # accepted when any outstanding SELL is already overcommitted.
        by_symbol: dict[str, list[float]] = {}
        for row in self.conn.execute(
                "SELECT symbol,quantity,filled_quantity FROM paper_orders "
                "WHERE side='SELL' AND state='OPEN'"):
            qty = float(row["quantity"])
            filled = float(row["filled_quantity"])
            sym = row["symbol"]
            if (not isinstance(sym, str) or not sym or sym == "CASH"
                    or not math.isfinite(qty) or not math.isfinite(filled)
                    or qty <= 0 or filled < 0 or filled >= qty):
                raise ValueError("invalid outstanding paper sell commitment")
            by_symbol.setdefault(sym, []).append(qty - filled)
        for sym, remaining in by_symbol.items():
            try:
                obligation = math.fsum(remaining)
            except OverflowError as exc:
                raise ValueError("paper sell reservation overflow") from exc
            if not math.isfinite(obligation) or obligation > self._position(sym):
                raise ValueError("paper outstanding sells exceed long holdings")
        return cash, reserved

    def _position(self, symbol: str) -> float:
        row = self.conn.execute(
            "SELECT quantity FROM paper_positions WHERE symbol=?", (symbol,)).fetchone()
        qty = float(row[0]) if row else 0.0
        if not math.isfinite(qty) or qty < 0:
            raise ValueError("nonfinite or negative paper position")
        return qty

    def stage(self, ticket: dict) -> bool:
        """Unapproved sandbox staging, never a reviewed or broker order."""
        with self._tx():
            return self._stage_in_tx(ticket, approval_nonce=None)

    def _stage_in_tx(self, ticket: dict, *, approval_nonce: str | None) -> bool:
        """Book an explicit paper order within an existing transaction."""
        if ticket.get("mode") != "paper_only":
            raise ValueError("stage requires an explicit PAPER-ONLY ticket")
        ident = ticket["order_id"]
        sym = ticket["symbol"]
        side = ticket["side"]
        qty = _valid_positive(ticket["quantity"])
        limit = _valid_positive(ticket["limit_price"])
        fee_input = ticket.get("commission_bps", 2.0)
        if (not isinstance(fee_input, (int, float))
                or isinstance(fee_input, bool)):
            raise TypeError("malformed paper order commission")
        bps = float(fee_input)
        if not math.isfinite(bps) or not 0 <= bps <= 1000:
            raise ValueError("malformed paper order commission")
        submitted_at = _utc(ticket["submitted_at"])
        if (not isinstance(ident, str) or not ident
                or not isinstance(sym, str) or not sym or sym == "CASH"
                or not isinstance(side, str) or side not in ("BUY", "SELL")):
            raise ValueError("malformed paper order intent")
        cash, reserved = self._account()
        exists = self.conn.execute(
            "SELECT * FROM paper_orders WHERE order_id=?", (ident,)).fetchone()
        if exists:
            if approval_nonce is not None:
                raise PaperStageDenied("approved_order_id_reused")
            # Exact economic equality is mandatory for a replayed ID. Relative or
            # absolute epsilons can hide material cashflow changes when
            # either quantity or unit price is very large.
            matching = (exists["symbol"] == sym and exists["side"] == side
                        and exists["quantity"] == qty
                        and exists["limit_price"] == limit
                        and exists["commission_bps"] == bps
                        and exists["submitted_at"] == submitted_at.isoformat()
                        and exists["approval_nonce"] is None)
            if not matching:
                raise ValueError("order id reused for a different intent")
            return False
        # Exact retry of a past order is read-only and may be acknowledged.
        # A NEW order may not be backdated before prior fills/settlement.
        self._advance_clock(submitted_at)
        notional = qty * limit
        full_reservation = notional * (1 + bps / 10000)
        if (not math.isfinite(notional) or notional <= 0
                or not math.isfinite(full_reservation)):
            raise ValueError("paper order notional overflow")
        if side == "BUY":
            need = full_reservation
            if cash - reserved < need:
                raise ValueError("insufficient settled uncommitted cash")
            self.conn.execute(
                "UPDATE paper_account SET reserved_cash=reserved_cash+? WHERE id=1",
                (need,))
        else:
            outstanding_rows = self.conn.execute(
                "SELECT quantity,filled_quantity FROM paper_orders "
                "WHERE symbol=? AND side='SELL' AND state='OPEN'",
                (sym,)).fetchall()
            try:
                outstanding = math.fsum(
                    float(row["quantity"]) - float(row["filled_quantity"])
                    for row in outstanding_rows)
            except OverflowError as exc:
                raise ValueError("paper sell reservation overflow") from exc
            if not math.isfinite(outstanding):
                raise ValueError("paper sell reservation overflow")
            if self._position(sym) < qty + outstanding:
                raise ValueError("paper sell exceeds unreserved long holdings")
        self.conn.execute(
            "INSERT INTO paper_orders(order_id,symbol,side,quantity,"
            "limit_price,commission_bps,submitted_at,approval_nonce) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (ident, sym, side, qty, limit, bps,
             submitted_at.isoformat(), approval_nonce))
        self._sync_buy_reservation_in_tx()  # exact current order intent
        return True

    def stage_verified_reduction(self, doc: dict, *, manifest: dict,
                                 risk_snapshot: dict, permit: dict,
                                 operator_policy, verification_key,
                                 now: str) -> dict:
        """Atomically consume signed approval and stage EXACT sell-only orders.

        This endpoint does not trust caller-provided approved flags. It
        verifies the permit and independently supplied risk again inside
        the transaction and reconciles the simulated account to the signed
        snapshot. A separate RFA adapter MUST recheck portfolio and order
        gates before invoking it. This is not permission to submit to a
        broker or to claim genuine market fills.
        """
        from reflexive.research.paper_authority import (
            decision_digest,
            verify_paper_release,
        )
        if doc.get("schema") != "rfa/1":
            raise ValueError("approved paper staging requires an RFA/1 decision")
        with self._tx():
            verdict = verify_paper_release(
                doc, manifest=manifest, risk_snapshot=risk_snapshot,
                permit=permit, operator_policy=operator_policy,
                verification_key=verification_key, now=now)
            if not verdict["paper_release_eligible"]:
                raise PaperStageDenied(
                    "independent_paper_release_rejected",
                    verdict["reason_codes"])
            nonce = str(permit["nonce"])
            if self.conn.execute(
                    "SELECT 1 FROM staged_paper_approvals WHERE nonce=?",
                    (nonce,)).fetchone():
                raise PaperStageDenied("paper_permit_nonce_already_staged")
            if self.conn.execute(
                    "SELECT 1 FROM paper_orders WHERE state='OPEN' LIMIT 1"
                    ).fetchone():
                raise PaperStageDenied("unreconciled_open_paper_orders")
            # Previous sell fills may have removed shares without yet
            # crediting proceeds into settled cash. The signed book only
            # checks cash and shares, so an unreported settlement receivable
            # could otherwise cause a false NAV and exposure calculation.
            if self.conn.execute(
                    "SELECT 1 FROM paper_settlements WHERE settled=0 LIMIT 1"
                    ).fetchone():
                raise PaperStageDenied("unsettled_paper_sale_proceeds")
            # Validate that this ledger truly represents the book bound to
            # the human-signed decision before staging ANY orders.
            self._account()
            positions = {
                p["ticker"]: p for p in doc["book"]["positions"]
            }
            for sym, row in positions.items():
                if sym == "CASH":
                    cash_value = float(row["market_value"])
                    cash, reserved = self._account()
                    if cash != cash_value or reserved != 0:
                        raise PaperStageDenied("paper_account_cash_stale")
                else:
                    if self._position(sym) != float(row["quantity"]):
                        raise PaperStageDenied("paper_account_position_stale")
            extras = {row["symbol"] for row in self.conn.execute(
                "SELECT symbol FROM paper_positions WHERE quantity>0")
                } - set(positions)
            if extras:
                raise PaperStageDenied("paper_unreported_holding")
            # The permit can be valid yet predates a completed future
            # settlement. Reject time travel even if book cash matches.
            try:
                self._advance_clock(_utc(now))
            except ValueError as exc:
                raise PaperStageDenied("paper_event_clock_backdated") from exc
            orders = doc["order_plan"]["orders"]
            for order in orders:
                if "commission_bps" not in order:
                    raise PaperStageDenied("signed_order_commission_missing")
                ticket = {**order, "submitted_at": now, "mode": "paper_only"}
                if not self._stage_in_tx(ticket, approval_nonce=nonce):
                    raise PaperStageDenied("approved_order_id_reused")
            import json
            self.conn.execute(
                "INSERT INTO staged_paper_approvals"
                "(nonce,signature,decision_sha256,staged_at,reviewer,order_ids)"
                " VALUES(?,?,?,?,?,?)",
                (nonce, permit["ed25519_signature"], decision_digest(doc),
                 _utc(now).isoformat(), str(permit["reviewer"]),
                 json.dumps([o["order_id"] for o in orders])))
            return {
                "scope": "verified_paper_risk_reduction_only",
                "approval_nonce": nonce,
                "n_orders_staged": len(orders),
                "broker_execution_allowed": False,
            }

    def fill(self, *, fill_id: str, order_id: str, quantity: float,
             price: float, observed_at: str, settles_at: str | None = None) -> bool:
        """Apply a *simulated* fill once. Do not infer real broker settlement."""
        qty = _valid_positive(quantity)
        px = _valid_positive(price)
        date = _utc(observed_at)
        if not isinstance(fill_id, str) or not fill_id:
            raise ValueError("fill id missing")
        settlement = _utc(settles_at) if settles_at is not None else None
        with self._tx():
            cash, _reserved = self._account()
            old = self.conn.execute(
                "SELECT * FROM paper_fills WHERE fill_id=?", (fill_id,)).fetchone()
            if old is not None:
                old_settlement = self.conn.execute(
                    "SELECT settles_at FROM paper_settlements WHERE fill_id=?",
                    (fill_id,)).fetchone()
                same_settlement = ((old_settlement is None and settlement is None)
                                   or (old_settlement is not None and settlement is not None
                                       and old_settlement["settles_at"] == settlement.isoformat()))
                if (same_settlement and old["order_id"] == order_id
                        and old["quantity"] == qty
                        and old["price"] == px
                        and old["created_at"] == date.isoformat()):
                    return False
                raise ValueError("same fill id has conflicting economic data")
            order = self.conn.execute(
                "SELECT * FROM paper_orders WHERE order_id=?", (order_id,)).fetchone()
            if not order or order["state"] != "OPEN":
                raise ValueError("paper order is missing, cancelled or fully filled")
            if date < _utc(order["submitted_at"]):
                raise ValueError("paper fill timestamp predates order submission")
            newer = self.conn.execute(
                "SELECT MAX(created_at) FROM paper_fills WHERE order_id=?",
                (order_id,)).fetchone()[0]
            if newer is not None and date < _utc(newer):
                raise ValueError("paper fill timestamps moved backward")
            remaining = float(order["quantity"] - order["filled_quantity"])
            if qty > remaining:
                raise ValueError("fill exceeds outstanding order quantity")
            side, symbol = order["side"], order["symbol"]
            limit = float(order["limit_price"])
            fee_bps = float(order["commission_bps"])
            if ((side == "BUY" and px > limit)
                    or (side == "SELL" and px < limit)):
                raise ValueError("simulated fill violates limit")
            if side == "BUY" and settlement is not None:
                raise ValueError("buy fill cannot specify an unmodeled settlement")
            gross = px * qty
            # Multiplication before dividing by 10_000 can overflow even
            # when the actual finite commission is representable.
            fee = gross * (fee_bps / 10000)
            proceeds = gross - fee
            if (not math.isfinite(gross) or not math.isfinite(fee)
                    or not math.isfinite(proceeds)):
                raise ValueError("paper fill cashflow overflow")
            self._advance_clock(date)
            current = self._position(symbol)
            if side == "BUY":
                reserve_release = qty * limit * (1 + fee_bps / 10000)
                expense = px * qty + fee
                if not math.isfinite(current + qty):
                    raise ValueError("paper position overflow")
                if cash < expense:
                    raise ValueError("settled cash insufficient at fill time")
                self.conn.execute(
                    "UPDATE paper_account SET cash=cash-?,reserved_cash=reserved_cash-? "
                    "WHERE id=1", (expense, reserve_release))
                self.conn.execute(
                    "INSERT INTO paper_positions(symbol,quantity) VALUES(?,?) "
                    "ON CONFLICT(symbol) DO UPDATE SET quantity=quantity+excluded.quantity",
                    (symbol, qty))
            else:
                if current < qty:
                    raise ValueError("paper sell exceeds actual long holdings")
                if settlement is None or settlement < date:
                    raise ValueError("sell fill needs valid later settlement time")
                self.conn.execute(
                    "UPDATE paper_positions SET quantity=quantity-? WHERE symbol=?",
                    (qty, symbol))
                self.conn.execute(
                    "INSERT INTO paper_settlements(fill_id,amount,settles_at) VALUES(?,?,?)",
                    (fill_id, proceeds, settlement.isoformat()))
            state = "FILLED" if qty == remaining else "OPEN"
            self.conn.execute(
                "UPDATE paper_orders SET filled_quantity=filled_quantity+?,state=? "
                "WHERE order_id=?", (qty, state, order_id))
            self.conn.execute(
                "INSERT INTO paper_fills(fill_id,order_id,quantity,price,"
                "commission,created_at) VALUES(?,?,?,?,?,?)",
                (fill_id, order_id, qty, px, fee, date.isoformat()))
            self._sync_buy_reservation_in_tx()  # rederive current order intent
            return True

    def cancel(self, order_id: str, *, cancelled_at: str) -> bool:
        """Cancel at an explicit UTC time; no silently invented replay clock."""
        at = _utc(cancelled_at)
        with self._tx():
            self._account()
            order = self.conn.execute(
                "SELECT * FROM paper_orders WHERE order_id=?", (order_id,)).fetchone()
            if order is None:
                raise KeyError("unknown paper order")
            if order["state"] != "OPEN":
                return False
            self._advance_clock(at)
            if order["side"] == "BUY":
                unused = (order["quantity"] - order["filled_quantity"]) * (
                    order["limit_price"] * (1 + order["commission_bps"] / 10000))
                self.conn.execute(
                    "UPDATE paper_account SET reserved_cash=reserved_cash-? WHERE id=1",
                    (unused,))
            self.conn.execute(
                "UPDATE paper_orders SET state='CANCELLED',cancelled_at=? "
                "WHERE order_id=?",
                (at.isoformat(), order_id))
            self._sync_buy_reservation_in_tx()
            return True

    def settle(self, *, asof: str) -> float:
        """Credit only matured sell proceeds; never fund buys before settlement."""
        now = _utc(asof)
        with self._tx():
            self._account()
            # A no-op future settlement check still advances the decision
            # clock: an earlier action cannot later use balances known now.
            self._advance_clock(now)
            entries = self.conn.execute(
                "SELECT fill_id,amount FROM paper_settlements "
                "WHERE settled=0 AND settles_at<=?", (now.isoformat(),)).fetchall()
            amounts = [float(row["amount"]) for row in entries]
            if any(not math.isfinite(x) or x < 0 for x in amounts):
                raise ValueError("nonfinite or invalid paper settlement receipt")
            try:
                total = math.fsum(amounts)
            except OverflowError as exc:
                raise ValueError("paper settlement aggregate overflow") from exc
            cash, _reserved = self._account()
            if not math.isfinite(total) or not math.isfinite(cash + total):
                raise ValueError("paper settlement aggregate overflow")
            for row in entries:
                self.conn.execute(
                    "UPDATE paper_settlements SET settled=1,settled_at=? "
                    "WHERE fill_id=?",
                    (now.isoformat(), row["fill_id"]))
            self.conn.execute("UPDATE paper_account SET cash=cash+? WHERE id=1",
                              (total,))
            self._account()
            return total

    def snapshot(self) -> dict:
        cash, reserved = self._account()
        # Never publish an overflowed SQLite SUM as spendable NAV or a
        # normal-looking snapshot. Validate every item before aggregation.
        pending_rows = self.conn.execute(
            "SELECT amount FROM paper_settlements WHERE settled=0").fetchall()
        amounts = [float(row["amount"]) for row in pending_rows]
        if any(not math.isfinite(x) or x < 0 for x in amounts):
            raise ValueError("nonfinite or invalid pending paper settlement")
        try:
            pending = math.fsum(amounts)
        except OverflowError as exc:
            raise ValueError("pending paper settlement aggregate overflow") from exc
        if not math.isfinite(pending):
            raise ValueError("pending paper settlement aggregate overflow")
        positions = {
            row["symbol"]: self._position(row["symbol"])
            for row in self.conn.execute(
                "SELECT symbol,quantity FROM paper_positions ORDER BY symbol")
        }
        orders = [dict(row) for row in self.conn.execute(
            "SELECT * FROM paper_orders ORDER BY order_id")]
        fills = [dict(row) for row in self.conn.execute(
            "SELECT * FROM paper_fills ORDER BY fill_id")]
        approved = [dict(row) for row in self.conn.execute(
            "SELECT * FROM staged_paper_approvals ORDER BY nonce")]
        return {
            "scope": "paper_simulation_only",
            "cash_settled": cash,
            "latest_event_at": (self.conn.execute(
                "SELECT latest_event_at FROM paper_event_clock WHERE id=1"
            ).fetchone() or [None])[0],
            "reserved_buy_cash": reserved,
            "available_buy_cash": cash - reserved,
            "unsettled_sell_proceeds": float(pending),
            "positions": positions,
            "orders": orders, "fills": fills,
            "approved_paper_reductions": approved,
            "broker_execution_allowed": False,
        }

    def close(self):
        self.conn.close()
