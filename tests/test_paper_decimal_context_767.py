"""Regression for deterministic model-only reservation and settlement arithmetic."""
from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, Decimal, Inexact, Overflow, Rounded, localcontext

import pytest

from reflexive.research.paper_cash_settlement import SettlementIntent
from reflexive.research.paper_order_ledger import (
    CancelIntent,
    ModeledFill,
    OrderIntent,
    PaperOrderReservationLedger,
    ReplaceIntent,
)
from reflexive.research.paper_session_replay import (
    SignalOrderIntent,
    SourceSessionPaperReplay,
)

D = Decimal
BARS = tuple(datetime(2026, 11, 16, 16, tzinfo=UTC) + timedelta(days=i) for i in range(4))


def buy_lifecycle():
    ledger = PaperOrderReservationLedger(D('1000'))
    first = ledger.submit(OrderIntent('submit', 'first', 'SPY', 'BUY', D('3'),
                                     D('101.25'), D('2.50'), BARS[0]))
    filled = ledger.fill(ModeledFill('fill', 'first', D('1'), D('100.125'),
                                    D('0.25'), BARS[1]))
    replaced = ledger.replace(ReplaceIntent('replace', 'first', 'second', D('2'),
                                            D('99.75'), D('1.50'), BARS[2]))
    cancelled = ledger.cancel(CancelIntent('cancel', 'second', BARS[3]))
    assert first.available_cash == D('693.75')
    assert filled.modeled_cash == D('899.625')
    assert filled.available_cash == D('694.875')
    assert replaced.available_cash == D('698.625')
    assert cancelled.available_cash == D('899.625')
    assert cancelled.positions == (('SPY', D('1')),)
    return first, filled, replaced, cancelled


def sale_lifecycle():
    ledger = SourceSessionPaperReplay(D('5'), {'SPY': D('2')}, source_sessions=BARS,
                                      settlement_lag_source_sessions=1)
    order = OrderIntent('submit', 'first', 'SPY', 'SELL', D('2'), D('101.25'),
                        D('2.50'), BARS[1])
    accepted = ledger.submit(SignalOrderIntent('signal', BARS[0], order))
    fill = ModeledFill('fill', 'first', D('1'), D('101.375'), D('0.25'), BARS[1])
    filled = ledger.fill(fill)
    assert ledger.fill(fill) == filled
    assert filled.account.modeled_cash == D('106.125')
    assert filled.unsettled_positive_sell_cash == D('101.125')
    assert filled.account.available_cash == D('2.75')
    settled = ledger.settle(SettlementIntent('settle', BARS[2]))
    assert settled.account.available_cash == D('103.875')
    assert settled.unsettled_positive_sell_cash == 0
    assert settled.broker_execution_allowed is False
    return accepted, filled, settled


@pytest.mark.parametrize('lifecycle', [buy_lifecycle, sale_lifecycle])
@pytest.mark.parametrize('overflow_trapped', [True, False])
def test_lifecycle_independent_of_callers_decimal_context(lifecycle, overflow_trapped):
    expected = lifecycle()
    with localcontext() as caller:
        caller.prec = 2
        caller.Emax = 1
        caller.Emin = -1
        caller.rounding = ROUND_DOWN
        caller.traps[Overflow] = overflow_trapped
        caller.traps[Inexact] = True
        caller.traps[Rounded] = True
        caller.clear_flags()
        assert lifecycle() == expected
        assert not any(caller.flags.values())
        assert caller.prec == 2 and caller.Emax == 1


def test_cap_boundary_is_not_rounded_by_caller():
    cash = D('999999999999999999999999999999')
    with localcontext() as caller:
        caller.prec = 2
        assert PaperOrderReservationLedger(cash).snapshot().modeled_cash == cash
        with pytest.raises(ValueError, match='initial cash'):
            PaperOrderReservationLedger(D('1e30'))


def test_rejected_reservation_remains_atomic_in_narrow_context():
    ledger = PaperOrderReservationLedger(D('1000'))
    before = ledger.snapshot()
    with localcontext() as caller:
        caller.prec = 2
        caller.Emax = 1
        with pytest.raises(ValueError, match='insufficient unreserved modeled cash'):
            ledger.submit(OrderIntent('submit', 'first', 'SPY', 'BUY', D('20'),
                                      D('100'), D('1'), BARS[0]))
        assert ledger.snapshot() == before
