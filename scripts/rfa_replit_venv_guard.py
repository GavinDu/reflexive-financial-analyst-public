"""Refuse qualification in a virtual environment with inherited site packages."""
from pathlib import Path


def require_isolated_venv(prefix, base_prefix, root, user_site_enabled):
    """Check the actual interpreter's venv configuration, not VIRTUAL_ENV."""
    prefix = Path(prefix).resolve()
    if (prefix == Path(base_prefix).resolve() or prefix.is_relative_to(root.resolve())
            or user_site_enabled is not False):
        raise ValueError("use an isolated external venv with user site disabled")
    with (prefix / "pyvenv.cfg").open(encoding="utf-8") as stream:
        config = stream.read(16385)
    if len(config) > 16384:
        raise ValueError("oversized venv configuration")
    values = []
    for line in config.splitlines():
        key, separator, value = line.partition("=")
        if separator and key.strip().lower() == "include-system-site-packages":
            values.append(value.strip().lower())
    if values != ["false"]:
        raise ValueError("venv must explicitly disable system site packages")
