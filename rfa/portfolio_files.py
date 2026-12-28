"""Where your own portfolio files live.

This repository is public, so real holdings, tax lots and tax settings never belong in it.
The tools look in the folder named by ``RFA_PORTFOLIO_DIR``, or in ``portfolio/`` when that
is not set. Git ignores ``portfolio/``. The made-up sample files are in ``examples/portfolio/``.
"""

from __future__ import annotations

import os
from pathlib import Path

PORTFOLIO_DIR_ENV = "RFA_PORTFOLIO_DIR"


def portfolio_file(name: str) -> Path:
    """The path of one of your files, read from the environment at each call."""
    return Path(os.environ.get(PORTFOLIO_DIR_ENV) or "portfolio") / name
