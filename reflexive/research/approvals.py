"""Who may approve a research change into the live flow, and how that is checked.

The research sandbox runs unattended (the daily paper pipeline, scheduled
jobs, coding agents). None of those may approve their own output. This
module holds the one policy both approval paths use:

* the legacy promotion protocol (``registry.finalize_promotion``), and
* the paper-pipeline fate review (``papers.approval``).

Rules enforced in code:

1. The reviewer must not be an automated actor (pipeline, research job,
   agent). Automated actor names are matched case-insensitively.
2. When an allowlist of human approvers is configured (``RFA_APPROVERS``,
   comma separated, or an explicit ``ApproverPolicy``), the reviewer must be
   on it.
3. Only the LATEST review decision on a case counts. An APPROVE followed by
   REJECT or MORE_EVIDENCE is not an approval.
4. The approval is bound to the SHA-256 of the evidence the reviewer saw. If
   the report changes after approval, the approval no longer applies.

Limits, stated plainly: this is process-level enforcement in Python. A
process with write access to the investigation store can still forge a
review row. Cryptographic signing would need a key the pipeline never holds
and is out of scope here.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_AUTOMATED_ACTORS = frozenset(
    {
        "research",
        "research-pipeline",
        "paper-pipeline",
        "pipeline",
        "automation",
        "scheduler",
        "agent",
        "claude",
        "bot",
    }
)
APPROVERS_ENV = "RFA_APPROVERS"


def _norm(name: str) -> str:
    return " ".join(str(name).split()).casefold()


@dataclass(frozen=True)
class ApproverPolicy:
    """Allowlist of human approvers plus names that are never approvers."""

    approvers: frozenset[str] = field(default_factory=frozenset)
    automated_actors: frozenset[str] = DEFAULT_AUTOMATED_ACTORS

    def __post_init__(self):
        auto = {_norm(a) for a in self.automated_actors}
        clash = {_norm(a) for a in self.approvers} & auto
        if clash:
            raise ValueError(
                f"automated actors cannot be approvers: {sorted(clash)}"
            )

    @classmethod
    def from_env(cls) -> ApproverPolicy:
        raw = os.environ.get(APPROVERS_ENV, "")
        names = frozenset(n.strip() for n in raw.split(",") if n.strip())
        return cls(approvers=names)

    def check_reviewer(self, reviewer: str) -> None:
        """Raise PermissionError unless ``reviewer`` may approve."""
        if not isinstance(reviewer, str) or not reviewer.strip():
            raise PermissionError("reviewer name is required")
        name = _norm(reviewer)
        if name in {_norm(a) for a in self.automated_actors}:
            raise PermissionError(
                f"automated actor {reviewer!r} cannot approve live changes"
            )
        if self.approvers and name not in {_norm(a) for a in self.approvers}:
            raise PermissionError(
                f"{reviewer!r} is not on the approver allowlist"
            )


def latest_review(reviews):
    """Most recent review by decision time; insertion order breaks ties."""
    if not reviews:
        return None
    indexed = list(enumerate(reviews))
    return max(indexed, key=lambda item: (item[1].decided_at, item[0]))[1]


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
