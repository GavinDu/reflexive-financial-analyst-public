"""Reproduce the eight Batch 15D warning witnesses without repairing filters.

Only already-loaded dependency warning classes are used. A missing class or a
warning that does not raise is unresolved, never a clean-policy witness.
The synthetic emissions run in the separate imports-only diagnostic.
"""
from __future__ import annotations

import sys
import warnings

PROBES = (
    ("urllib3.exceptions", "DependencyWarning", "RFA dependency filter probe", "__main__"),
    ("numba.core.errors", "NumbaExperimentalFeatureWarning", "RFA dependency filter probe", "__main__"),
    ("builtins", "Warning", "the matrix subclass is not the recommended way", "__main__"),
    ("builtins", "Warning", "torch::jit::fuser::cuda", "__main__"),
    ("torch.jit._trace", "TracerWarning", "RFA dependency filter probe", "torch.foo"),
    ("builtins", "Warning", "numpy.ndarray size changed", "__main__"),
    ("builtins", "Warning", "numpy.ufunc size changed", "__main__"),
    ("builtins", "Warning", "numpy.dtype size changed", "__main__"),
)


def _first_match(category: type[Warning], message: str, module: str) -> dict | None:
    for index, (action, msg, cls, mod, line) in enumerate(warnings.filters):
        if ((msg is None or msg.match(message)) and issubclass(category, cls)
                and (mod is None or mod.match(module)) and line in (0, 1)):
            return {"index": index, "action": action}
    return None


def probe_dependency_filters() -> dict:
    original = warnings.filters
    before = original[:]
    results = []
    for module_name, name, message, emitting_module in PROBES:
        loaded = sys.modules.get(module_name)
        category = getattr(loaded, name, None)
        row = {"category": f"{module_name}.{name}", "message": message,
               "module": emitting_module, "first_matching_filter": None}
        if not isinstance(category, type) or not issubclass(category, Warning):
            row["outcome"] = "category_unavailable"
        else:
            row["first_matching_filter"] = _first_match(category, message, emitting_module)
            raised = False
            # Record displayed warnings without adding or promoting any rule.
            # Fresh registries avoid a false pass from prior synthetic emissions.
            with warnings.catch_warnings(record=True) as shown:
                try:
                    warnings.warn_explicit(message, category, "<rfa-dependency-probe>",
                                           1, module=emitting_module, registry={})
                except category:
                    raised = True
            row["outcome"] = "raised" if raised else "shown" if shown else "suppressed"
        results.append(row)
    preserved = warnings.filters is original and warnings.filters == before
    raised_count = sum(row["outcome"] == "raised" for row in results)
    return {"probes": results, "expected_count": len(PROBES),
            "raised_count": raised_count,
            "suppressed_count": sum(row["outcome"] == "suppressed" for row in results),
            "unavailable_count": sum(row["outcome"] == "category_unavailable" for row in results),
            "filters_preserved": preserved,
            "observed_policy_clean": preserved and raised_count == len(PROBES)}
