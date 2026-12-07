"""Financial consistency guards for the single-execution native adapter."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext

import numpy as np

CENT = Decimal("0.01")


def _number(value: object) -> Decimal:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (str, int, float, Decimal, np.integer, np.floating)
    ):
        raise TypeError("native financial receipt is not numeric")
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("native financial receipt is not numeric") from exc
    if not number.is_finite() or number < 0 or number > Decimal("1e18"):
        raise ValueError("native financial receipt outside supported range")
    return number


def _receipt_number(value: object) -> Decimal:
    """Normalize wrong Python types at the public financial receipt boundary.

    Callers already handle invalid receipt content as ValueError. Do not
    let a private parser TypeError bypass that established contract.
    """
    try:
        return _number(value)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc


def require_native_fee(
    quantity: object, price: object, fee: object, cost_bps: float
) -> None:
    """Check both sides of configured maker/taker cost, with one-cent rounding tolerance."""
    qty, px, paid, bps = map(_receipt_number, (quantity, price, fee, cost_bps))
    if qty <= 0 or qty != qty.to_integral_value() or px <= 0 or bps > 1000:
        raise ValueError("native commission inputs invalid")
    with localcontext() as ctx:
        ctx.prec = 64
        # Match the exact Decimal rate passed to MakerTakerFeeModel.
        expected = qty * px * Decimal(str(float(bps) / 10_000.0))
        if paid != paid.quantize(CENT):
            raise ValueError("native commission must be denominated in USD cents")
        if (bps == 0 and paid != 0) or abs(paid - expected) > CENT:
            raise ValueError(
                "native commission inconsistent with configured venue fee policy"
            )


def require_final_balances(
    report_total: object,
    report_free: object,
    snapshot_total: object,
    snapshot_free: object,
    ledger_cash: object,
) -> None:
    """Reject missing/nonfinite/negative balances and reconcile all cash witnesses."""
    total, free, snap_total, snap_free, ledger = map(
        _receipt_number,
        (report_total, report_free, snapshot_total, snapshot_free, ledger_cash),
    )
    if free > total or snap_free > snap_total:
        raise ValueError("native free cash exceeds total cash")
    if any(
        abs(a - b) > CENT
        for a, b in ((total, snap_total), (free, snap_free), (total, ledger))
    ):
        raise ValueError("Nautilus native and reconstructed cash do not reconcile")


def require_position_keys(snapshot: dict, symbols) -> None:
    """An omitted native position is not evidence of zero inventory."""
    if type(snapshot) is not dict or set(snapshot) != set(symbols):
        raise ValueError(
            "native position snapshot does not cover exact source universe"
        )
    for value in snapshot.values():
        qty = _receipt_number(value)
        if qty != qty.to_integral_value():
            raise ValueError("native position must be whole-share inventory")


def require_position_reconciliation(
    snapshot: dict, ledger, target_symbols, source_symbols
) -> list[str]:
    """Reconcile registered targets; unregistered sources must have no ledger exposure.

    Unregistered source columns are valuation inputs only, not native positions.
    Never manufacture a native zero or excuse a missing registered witness.
    """
    targets, sources = list(target_symbols), list(source_symbols)
    if (
        not targets
        or len(set(targets)) != len(targets)
        or len(set(sources)) != len(sources)
        or not set(targets) <= set(sources)
        or ledger.empty
        or not ledger.columns.is_unique
        or list(ledger.columns) != sources
    ):
        raise ValueError("invalid native position reconciliation scope")
    require_position_keys(snapshot, targets)
    unregistered = [symbol for symbol in sources if symbol not in targets]
    for symbol in unregistered:
        series = ledger[symbol]
        if (
            getattr(series.dtype, "kind", "") not in "iuf"
            or not np.isfinite(series.to_numpy(dtype=float)).all()
            or not series.eq(0).all()
        ):
            raise ValueError(
                f"unregistered source has nonzero or invalid ledger exposure: {symbol}"
            )
    for symbol in targets:
        ledger_shares = _receipt_number(ledger[symbol].iloc[-1])
        native_shares = _receipt_number(snapshot[symbol])
        if ledger_shares != native_shares:
            raise RuntimeError(
                "Nautilus native and reconstructed positions do not reconcile: "
                f"{symbol} native={native_shares}, ledger={ledger_shares}"
            )
    return unregistered
