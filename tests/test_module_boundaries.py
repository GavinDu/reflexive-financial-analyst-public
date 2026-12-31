"""Module boundaries of the research stack (docs/MODULE_BOUNDARIES.md).

The map below is the enforced form of that document. Each group owns a set of
modules (longest prefix wins). A module may import only the groups its own
group allows, plus the listed exceptions, each with its reason. Imports are
read from the source (AST), including imports inside functions.

Modules outside the map (engines, execution ledgers, the platform, ``rfa``)
are not checked here; ARCHITECTURE.md and the layered quant architecture
document own them. A mapped module may still not import them unless allowed.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOTS = ("reflexive", "data_loader", "rfa", "rfa_core")

GROUPS: dict[str, tuple[str, ...]] = {
    # The door to the core library written in Rust (crates/). Numbers in, numbers out.
    "core": ("rfa_core",),
    # Shapes and invariants of provider data. No computation, no I/O policy.
    "data_contracts": (
        "data_loader.providers.schema",
        "data_loader.providers.contract",
        "data_loader.news",
        "data_loader.vintages",
        "data_loader.provenance_lineage",
        "data_loader.receipts",
        "data_loader.source_vintage",
    ),
    # Everything else in data_loader: acquisition, syncs, stores, CLIs.
    "data_adapters": ("data_loader",),
    # Shapes the research produces and consumes.
    "research_contracts": (
        "reflexive.research.belief_contracts",
        "reflexive.research.causal_claims",
        "reflexive.research.probability_contract",
        "reflexive.research.model_training",
        "reflexive.research.skill_contracts",
        "reflexive.research.stand_in_contracts",
        "reflexive.research.papers.intake",
        "reflexive.exploration.contracts",
        "reflexive.event_analogs.contracts",
        "reflexive.event_analogs.curve_contracts",
        "reflexive.ideas.contracts",
        "reflexive.ideas.vocabulary",
        "reflexive.causes.contracts",
    ),
    # Pure functions with no internal imports.
    "shared_tools": (
        "reflexive.research.selection_bias",
        "reflexive.research.skill_checks",
        "reflexive.research.stand_ins",
        "reflexive.research.purged_folds",
        "reflexive.research.research_splits",
        "reflexive.research.papers.sandbox",
        "reflexive.research.papers.errors",
    ),
    "belief": (
        "reflexive.research.hypothesis_registry",
        "reflexive.research.public_belief",
    ),
    # Reserved: the belief-game estimator and causal-graph fitting go here.
    "belief_game": ("reflexive.research.belief_game",),
    "backtest": (
        "reflexive.research.backtest",
        "reflexive.research.risk",
        "reflexive.research.baselines",
        "reflexive.research.winloss",
    ),
    "paper_pipeline": ("reflexive.research.papers",),
    "paper_evaluators": (
        "reflexive.research.papers.simulation",
        "reflexive.research.papers.provider_evaluator",
    ),
    "sandbox_candidates": ("reflexive.research.sandbox_candidates",),
    "exploration": ("reflexive.exploration",),
    "event_analogs": ("reflexive.event_analogs",),
    "ideas": ("reflexive.ideas",),
    "cause_discovery": ("reflexive.causes",),
    "allocation": ("reflexive.research.allocator", "reflexive.research.target_mix"),
    "registry": ("reflexive.research.registry",),
    "approval_gate": (
        "reflexive.research.approvals",
        "reflexive.research.papers.approval",
        "reflexive.research.promotion",
        "reflexive.research.broker_boundary",
    ),
}

# Outward rules. None = not checked outward (only inbound rules apply).
ALLOWED: dict[str, set[str] | None] = {
    "core": {"core"},  # its own extension
    "data_contracts": {"data_contracts"},
    "data_adapters": {"data_contracts", "data_adapters"},
    "research_contracts": {"research_contracts", "data_contracts", "shared_tools"},
    "shared_tools": {"core", "shared_tools"},
    "belief": {"belief", "core", "research_contracts", "data_contracts", "shared_tools"},
    "belief_game": {"belief_game", "belief", "core", "research_contracts", "data_contracts",
                    "shared_tools"},
    "backtest": {"backtest", "core", "shared_tools"},
    "paper_pipeline": {"core", "paper_pipeline", "research_contracts", "shared_tools",
                       "registry"},
    "paper_evaluators": {"core", "paper_evaluators", "paper_pipeline", "research_contracts",
                         "data_contracts", "data_adapters", "shared_tools", "registry"},
    "sandbox_candidates": {"core"},
    "exploration": {"core", "exploration", "research_contracts", "paper_pipeline",
                    "shared_tools"},
    "event_analogs": {"core", "event_analogs", "research_contracts", "data_contracts",
                      "shared_tools"},
    "ideas": {"core", "ideas", "research_contracts", "paper_pipeline", "shared_tools"},
    "cause_discovery": {"cause_discovery", "core", "research_contracts", "data_contracts",
                        "shared_tools"},
    "allocation": {"allocation", "core", "research_contracts", "shared_tools"},
    "registry": None,
    "approval_gate": None,
}

# Individual edges that cross a rule on purpose.
EXCEPTIONS: dict[tuple[str, str], str] = {
    ("data_loader.providers.contract", "rfa_core"):
        "which snapshots a decision could have used is a rule of the contract itself",
    ("reflexive.research.hypothesis_registry", "reflexive.research.approvals"):
        "freezing a cohort records the independent reviewer's approval",
    ("reflexive.research.papers.approval", "reflexive.research.approvals"):
        "the paper approval path is the only writer of a paper approval",
    ("reflexive.research.papers.approval", "reflexive.research.registry"):
        "approval binds the candidate record it approves",
}

# Existing edges that break a rule. Listed so they stay visible and no new
# ones appear; each should be removed, not added to.
KNOWN_DEBT: dict[tuple[str, str], str] = {
    ("data_loader.consumed_panels", "rfa.source_files"):
        "loader reads source files through an rfa helper; move the helper into data_loader",
    ("data_loader.market_calendar", "rfa.source_files"):
        "same rfa helper as consumed_panels",
    ("data_loader.market", "reflexive.core.config"):
        "loader reads core config; pass settings in instead",
    ("data_loader.market", "reflexive.utils"):
        "loader uses a core utility; move it into data_loader",
}
# Contract files that also hold a store (split pending).
CONTRACT_FILES_WITH_STORE = {
    "data_loader.vintages": "VintageValue shares a file with the SQLite VintageStore",
    "data_loader.news": "NewsEvent shares a file with the SQLite NewsDB",
}

# Groups that may never be reached, even indirectly, from these groups.
TRANSITIVE_FORBIDDEN: dict[str, set[str]] = {
    "exploration": {"data_adapters", "registry", "approval_gate", "allocation",
                    "belief", "belief_game", "backtest", "paper_evaluators"},
    "event_analogs": {"data_adapters", "registry", "approval_gate", "allocation",
                      "exploration", "paper_pipeline", "paper_evaluators"},
    "ideas": {"data_adapters", "registry", "approval_gate", "allocation", "exploration",
              "event_analogs", "belief", "belief_game", "backtest", "paper_evaluators"},
    "cause_discovery": {"data_adapters", "registry", "approval_gate", "allocation", "exploration",
                        "event_analogs", "ideas", "belief", "belief_game", "backtest",
                        "paper_pipeline", "paper_evaluators"},
    "allocation": {"data_adapters", "registry", "approval_gate", "exploration", "ideas",
                   "cause_discovery", "event_analogs", "paper_pipeline", "paper_evaluators", "belief", "belief_game"},
    "research_contracts": {"data_adapters", "registry", "approval_gate", "exploration",
                           "event_analogs", "ideas", "cause_discovery", "paper_pipeline", "paper_evaluators",
                           "belief", "belief_game", "backtest", "allocation"},
}

# Who may import the approval gate at all (inbound rule).
APPROVAL_GATE_IMPORTERS = {"approval_gate", "registry"}


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(REPO).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


@cache
def _modules() -> dict[str, Path]:
    out = {}
    for root in ROOTS:
        for p in (REPO / root).rglob("*.py"):
            if "__pycache__" not in p.parts:
                out[_module_name(p)] = p
    return out


@cache
def _imports(module: str) -> frozenset[str]:
    path = _modules()[module]
    pkg = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
    known = _modules()
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".")
                base = base[: len(base) - (node.level - 1)]
                name = ".".join([*base, *([node.module] if node.module else [])])
            else:
                name = node.module or ""
            for alias in node.names:
                sub = f"{name}.{alias.name}"
                found.add(sub if sub in known else name)
    return frozenset(m for m in found if m.split(".")[0] in ROOTS)


def group_of(module: str) -> str | None:
    best, best_len = None, -1
    for group, prefixes in GROUPS.items():
        for p in prefixes:
            if (module == p or module.startswith(p + ".")) and len(p) > best_len:
                best, best_len = group, len(p)
    return best


def _resolve(name: str) -> str | None:
    """The module a dotted import refers to (a module, or the package holding it)."""
    known = _modules()
    while name and name not in known:
        name = name.rpartition(".")[0]
    return name or None


def test_every_mapped_prefix_exists_or_is_reserved():
    known = _modules()
    for group, prefixes in GROUPS.items():
        for p in prefixes:
            exists = p in known or any(m.startswith(p + ".") for m in known)
            assert exists or group == "belief_game", f"{group}: {p} matches no module"


def test_research_stack_files_are_all_mapped():
    for m in _modules():
        if m.startswith(("reflexive.exploration", "reflexive.event_analogs", "reflexive.ideas",
                         "reflexive.causes", "reflexive.research.papers")):
            assert group_of(m) is not None, m


def test_outward_dependencies_follow_the_map():
    problems = []
    for module in sorted(_modules()):
        group = group_of(module)
        allowed = ALLOWED.get(group) if group else None
        if allowed is None:
            continue
        for imp in sorted(_imports(module)):
            target = _resolve(imp)
            if target is None:
                continue
            tgroup = group_of(target)
            if tgroup in allowed or (module, target) in EXCEPTIONS \
                    or (module, target) in KNOWN_DEBT:
                continue
            problems.append(f"{module} ({group}) -> {target} ({tgroup})")
    assert not problems, "boundary violations:\n" + "\n".join(problems)


def test_the_rust_core_has_one_door():
    """Only ``rfa_core`` loads the extension, so one check covers every caller."""
    doors = [
        m for m, path in sorted(_modules().items())
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if (isinstance(node, ast.Import)
            and any(a.name == "rfa_core._native" for a in node.names))
        or (isinstance(node, ast.ImportFrom) and not node.level
            and (node.module == "rfa_core._native"
                 or node.module == "rfa_core" and any(a.name == "_native" for a in node.names)))
    ]
    assert doors == ["rfa_core"]


def test_only_the_approval_gate_and_registry_reach_the_approval_gate():
    problems = []
    for module in sorted(_modules()):
        group = group_of(module)
        if group is None or group in APPROVAL_GATE_IMPORTERS:
            continue
        for imp in _imports(module):
            target = _resolve(imp)
            if target and group_of(target) == "approval_gate" \
                    and (module, target) not in EXCEPTIONS:
                problems.append(f"{module} -> {target}")
    assert not problems, problems


def _closure(module: str) -> set[str]:
    seen, todo = set(), [module]
    while todo:
        m = todo.pop()
        if m in seen or m not in _modules():
            continue
        seen.add(m)
        todo += [t for t in (_resolve(i) for i in _imports(m)) if t]
    return seen


def test_known_debt_still_exists():
    """A fixed debt entry must be deleted from the list, so the list stays true."""
    for module, target in KNOWN_DEBT:
        assert any(_resolve(i) == target for i in _imports(module)), (module, target)


def test_forbidden_groups_are_not_reached_indirectly():
    problems = []
    for module in sorted(_modules()):
        group = group_of(module)
        banned = TRANSITIVE_FORBIDDEN.get(group or "")
        if not banned:
            continue
        for reached in sorted(_closure(module)):
            if group_of(reached) in banned:
                problems.append(f"{module} ({group}) reaches {reached} ({group_of(reached)})")
    assert not problems, "\n".join(problems)


def test_contract_modules_hold_no_io_or_network():
    banned = {"requests", "httpx", "urllib", "socket", "subprocess", "sqlite3",
              "yfinance", "fredapi", "openai", "google"}
    for module, path in _modules().items():
        if group_of(module) not in ("data_contracts", "research_contracts") \
                or module in CONTRACT_FILES_WITH_STORE:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                names = [node.module or ""]
            assert not any(n.split(".")[0] in banned for n in names), (module, names)
