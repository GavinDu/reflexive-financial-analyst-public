"""Broker-write boundary: deliberately non-authorizing until external governance exists.

This is a separate fail-closed adapter contract, not a broker integration.
Research documents, model output, CLI flags and paper permits cannot grant
live execution. A future live adapter must be independently reviewed and
must replace this deny-only implementation under a separate release issue.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, NoReturn


class DecisionState(str, Enum):
    RESEARCH_ONLY = "research_only"
    VALIDATED = "validated"
    HUMAN_APPROVED = "human_approved"
    PAPER_ELIGIBLE = "paper_eligible"


@dataclass(frozen=True)
class BrokerWriteDenied(PermissionError):
    reason_code: str = "live_broker_writes_not_authorized"

    def __str__(self) -> str:
        return self.reason_code


def authorize_broker_write(
    proposal: Any,
    *,
    approval: Any = None,
    policy: Any = None,
    verification_key: Any = None,
) -> NoReturn:
    """Unconditionally deny all broker writes, including forged approvals.

    No parameter is an authorization capability. The intentional absence of
    a success path is the enforceable live-capital release boundary.
    """
    raise BrokerWriteDenied()


def submit_broker_order(*args: Any, **kwargs: Any) -> NoReturn:
    """Fail closed even when called directly rather than through the CLI."""
    raise BrokerWriteDenied()
