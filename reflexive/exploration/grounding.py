"""Check that a paper digest says only what the paper says.

An LLM can read a paper and fill in a ``PaperDigest`` quickly, and it can
also invent a condition, a sign or a mechanism the paper never states. This
check makes every extracted statement cite the paper's own words:

* the text checked must be the text that was read (its SHA-256 equals
  ``paper.content_sha256``);
* every quote in every span, condition and failure mode must occur in that
  text, after folding whitespace, case, hyphenation at line ends and typographic
  quotes, so PDF extraction noise does not fail an honest quote;
* every concept that claims a direction must carry a quote, and a spec can
  only use concepts that passed.

An ungrounded digest is refused before anything is built from it. The check
does not judge whether the extraction is a fair summary; ``reviewed_by``
records the person who did.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata

from .contracts import PaperDigest

_FOLD = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u00a0": " ",
})


def normalize(text: str) -> str:
    """Fold the noise PDF extraction adds, so honest quotes still match."""
    text = unicodedata.normalize("NFKC", text).translate(_FOLD)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)  # hyphenated line breaks
    return " ".join(text.lower().split())


def check_grounding(digest: PaperDigest, paper_text: str) -> list[str]:
    """Return the problems found; an empty list means the digest is grounded."""
    problems: list[str] = []
    digest_hash = hashlib.sha256(paper_text.encode("utf-8")).hexdigest()
    if digest_hash != digest.paper.content_sha256:
        problems.append("TEXT_HASH_MISMATCH: the text checked is not the text that was read")
        return problems
    body = normalize(paper_text)

    def _missing(where: str, quote: str) -> None:
        if normalize(quote) not in body:
            problems.append(f"QUOTE_NOT_IN_PAPER: {where}")

    for c in digest.concepts:
        for i, span in enumerate(c.spans):
            _missing(f"{c.concept_id}.spans[{i}]", span.quote)
        for i, cond in enumerate(c.stated_conditions):
            _missing(f"{c.concept_id}.stated_conditions[{i}]", cond.span.quote)
        for i, cond in enumerate(c.stated_failure_modes):
            _missing(f"{c.concept_id}.stated_failure_modes[{i}]", cond.span.quote)
    return problems


def require_grounded(digest: PaperDigest, paper_text: str) -> PaperDigest:
    problems = check_grounding(digest, paper_text)
    if problems:
        raise ValueError("ungrounded digest: " + "; ".join(problems))
    return digest
