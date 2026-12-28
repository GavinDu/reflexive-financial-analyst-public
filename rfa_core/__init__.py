"""The one door to the project's core library, which is written in Rust (``crates/``).

Every module that uses the core takes it from here::

    from rfa_core import native as _native

``native`` is the extension ``rfa_core._native``. Installing the project compiles it, so
Rust is needed to install and there is no Python copy to fall back to. A missing build,
a broken one, or one left over from older source stops here with the command that fixes it.

This package imports nothing else from the project, reads no data and writes none.
"""

from __future__ import annotations

# The version in crates/*/Cargo.toml. Raise both when a result or a signature changes.
CORE_VERSION = "0.12.0"
_REBUILD = "python -m pip install -e . (needs Rust, see https://rustup.rs)"

try:
    import rfa_core._native as native
except ModuleNotFoundError as exc:
    if exc.name != "rfa_core._native":
        raise
    raise ImportError(f"the Rust core is not built; build it with: {_REBUILD}") from exc

_built = getattr(native, "__version__", None)
if _built != CORE_VERSION:
    raise ImportError(
        f"the Rust core here is version {_built} and this code needs "
        f"{CORE_VERSION}; rebuild it with: {_REBUILD}")


__all__ = ["CORE_VERSION", "native"]
