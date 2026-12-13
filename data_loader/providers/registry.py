"""Wire providers in from configuration that lives outside the repository.

The public repository ships no provider configuration and no data. A local
config file (JSON or YAML) names each provider by a factory import path plus
options, for example::

    {
      "providers": [
        {"factory": "data_loader.providers.news_snapshots:NewsSnapshotDirectoryProvider",
         "options": {"root": "~/data/daily-news-data-1"}},
        {"factory": "my_private_feeds.positions:make_provider",
         "options": {"path": "~/private/positions"}}
      ]
    }

Point ``RFA_DATA_PROVIDERS`` at that file, or pass its path explicitly. The
factory is imported and called with ``options`` as keyword arguments, so only
load config files you wrote yourself.
"""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .contract import DataProvider, ProviderError

ENV_VAR = "RFA_DATA_PROVIDERS"


class ProviderRegistry:
    """Provider lookup by id; the only place the core discovers feeds."""

    def __init__(self) -> None:
        self._providers: dict[str, DataProvider] = {}

    def register(self, provider: DataProvider) -> DataProvider:
        if not isinstance(provider, DataProvider):
            raise TypeError(f"{type(provider).__name__} does not implement DataProvider")
        pid = provider.provider_id
        if pid in self._providers:
            raise ProviderError(f"provider id {pid!r} is already registered")
        self._providers[pid] = provider
        return provider

    def get(self, provider_id: str) -> DataProvider:
        try:
            return self._providers[provider_id]
        except KeyError:
            raise ProviderError(f"no provider registered as {provider_id!r}") from None

    def __iter__(self) -> Iterator[DataProvider]:
        return iter(self._providers.values())

    def __len__(self) -> int:
        return len(self._providers)

    def __contains__(self, provider_id: object) -> bool:
        return provider_id in self._providers

    @classmethod
    def from_config(cls, source: str | Path | Mapping[str, Any]) -> ProviderRegistry:
        config = source if isinstance(source, Mapping) else _read_config(Path(source))
        entries = config.get("providers")
        if not isinstance(entries, list):
            raise ProviderError("provider config needs a 'providers' list")
        registry = cls()
        for i, entry in enumerate(entries):
            if not isinstance(entry, Mapping) or not isinstance(entry.get("factory"), str):
                raise ProviderError(f"provider entry {i} needs a 'factory' string")
            unknown = set(entry) - {"factory", "options", "enabled"}
            if unknown:
                raise ProviderError(f"provider entry {i} has unknown keys {sorted(unknown)}")
            if entry.get("enabled", True) is False:
                continue
            options = entry.get("options", {})
            if not isinstance(options, Mapping):
                raise ProviderError(f"provider entry {i} 'options' must be an object")
            factory = _resolve(entry["factory"])
            registry.register(factory(**dict(options)))
        return registry

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ProviderRegistry:
        """Registry from ``$RFA_DATA_PROVIDERS``; empty when it is unset."""
        env = os.environ if environ is None else environ
        path = env.get(ENV_VAR, "").strip()
        return cls.from_config(path) if path else cls()


def _read_config(path: Path) -> Mapping[str, Any]:
    path = path.expanduser()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProviderError(f"cannot read provider config {path}: {exc}") from exc
    import yaml

    try:
        if path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
    except (ValueError, yaml.YAMLError) as exc:
        raise ProviderError(f"provider config {path} is not valid: {exc}") from exc
    if not isinstance(data, Mapping):
        raise ProviderError(f"provider config {path} must be an object")
    return data


def _resolve(spec: str):
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ProviderError(f"factory {spec!r} must look like 'package.module:callable'")
    try:
        target: Any = importlib.import_module(module_name)
        for part in attr.split("."):
            target = getattr(target, part)
    except (ImportError, AttributeError) as exc:
        raise ProviderError(f"cannot load provider factory {spec!r}: {exc}") from exc
    if not callable(target):
        raise ProviderError(f"provider factory {spec!r} is not callable")
    return target
