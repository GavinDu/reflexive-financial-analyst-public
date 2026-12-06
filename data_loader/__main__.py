"""Command-line entry point for the shared data loader package."""

from __future__ import annotations

import sys

from .news import _cli_validate


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "validate":
        return _cli_validate(sys.argv[2])
    print("usage: python -m data_loader validate events.json")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
