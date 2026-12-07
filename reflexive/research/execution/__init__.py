"""Research-only, non-broker execution modeling."""

from .authority import (
    ExecutionAuthorityRequest,
    ExecutionMode,
    KillSwitchReceipt,
    PaperOrderPermit,
    authorize_order_release,
    make_kill_switch_transition,
    verify_kill_switch_history,
    verify_paper_order_permit,
)
from .ladder import propose_levels

__all__ = [
    "ExecutionAuthorityRequest",
    "ExecutionMode",
    "KillSwitchReceipt",
    "PaperOrderPermit",
    "authorize_order_release",
    "make_kill_switch_transition",
    "propose_levels",
    "verify_kill_switch_history",
    "verify_paper_order_permit",
]
