"""The one door to the project's core library, which is written in Rust (``crates/``).

Every module that uses the core takes it from here::

    from rfa_core import native as _native

``native`` is the built extension ``rfa_core_native``, or ``None`` when it is not
installed. Then the Python reference next to each caller runs instead and gives the
same floats (``tests/test_core_exact.py``).

A build that is broken, or that belongs to another version of the source, stops here
with the command that fixes it. It never runs quietly with older rules.

This package imports nothing else from the project, reads no data and writes none.
"""

from __future__ import annotations

# The version in crates/*/Cargo.toml. Raise both when a result or a signature changes.
CORE_VERSION = "0.2.0"
_REBUILD = "python -m pip install ./crates/rfa-py"

try:
    import rfa_core_native as native
except ModuleNotFoundError as exc:
    if exc.name != "rfa_core_native":
        raise
    native = None
else:
    _built = getattr(native, "__version__", "0.1.0")
    if _built != CORE_VERSION:
        raise ImportError(
            f"the installed Rust core is version {_built} and this code needs "
            f"{CORE_VERSION}; rebuild it with: {_REBUILD}")


def available() -> bool:
    """Is the Rust core installed here?"""
    return native is not None


__all__ = ["CORE_VERSION", "available", "native"]
