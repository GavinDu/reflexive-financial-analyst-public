"""Errors shared by the paper pipeline, its evaluators and the exploration module.

Kept in a module of its own, with no imports, so that code which only needs to
reject an evaluation does not pull in the candidate registry.
"""

from __future__ import annotations


class EvaluationRejected(Exception):
    """Raised by an evaluator when a candidate cannot be fairly evaluated.

    The candidate is discarded with these reason codes instead of being
    assessed, for example LOOKAHEAD_DETECTED.
    """

    def __init__(self, reason_codes: tuple[str, ...], detail: str = ""):
        super().__init__(f"{', '.join(reason_codes)}: {detail}")
        self.reason_codes = tuple(reason_codes)
        self.detail = detail
