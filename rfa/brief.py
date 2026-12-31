"""Render the accumulated RFA document as a concise Markdown brief."""

from __future__ import annotations

import html
import math
from copy import deepcopy

from rfa.execution_gate import apply as recompute_paper_screen
from rfa.gate import apply as recompute_advisory_gate


def _section(doc: dict, name: str) -> dict:
    """Do not turn explicitly malformed research evidence into missing data."""
    if name not in doc:
        return {}
    value = doc[name]
    if not isinstance(value, dict):
        raise TypeError(f"RFA brief {name} section must be a mapping")
    return value


def _number(value: object, name: str, *, nonnegative: bool = False) -> float:
    if type(value) not in (float, int):
        raise TypeError(f"RFA brief {name} must be strictly numeric")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid RFA brief {name}: not representable") from exc
    if not math.isfinite(number) or (nonnegative and number < 0):
        raise ValueError(f"invalid RFA brief {name}: nonfinite or negative")
    return number


def _pct(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{_number(value, 'percent metric'):.1%}"


def _money(value: object, name: str) -> float:
    if value is None:
        return 0.0
    return _number(value, name, nonnegative=True)


def _display(value: object, field: str, *, limit: int = 2048) -> str:
    """Render one untrusted value as harmless inline Markdown text only."""
    if (
        type(value) is not str
        or not value
        or len(value) > limit
        or not value.isprintable()
    ):
        raise ValueError(
            f"invalid RFA brief {field}: bounded single-line text required"
        )
    # Escape raw HTML/entities first. Markdown emphasis, code spans and links
    # are also escaped: input remains unchanged in the stored RFA document.
    escaped = html.escape(value, quote=False)
    special = {"\\", "`", "*", "_", "[", "]", "|"}
    return "".join("\\" + char if char in special else char for char in escaped)


def _display_list(value: object, field: str) -> list[str]:
    if not isinstance(value, list) or len(value) > 1000:
        raise ValueError(f"invalid RFA brief {field}: text list required")
    return [_display(item, field) for item in value]


def apply(doc: dict) -> dict:
    if not isinstance(doc, dict):
        raise TypeError("RFA brief requires a document mapping")
    out = deepcopy(doc)
    regime = _section(doc, "regime")
    proposal = _section(doc, "proposal")
    book = _section(doc, "book")
    tax = _section(doc, "tax_costs")
    plan = _section(doc, "order_plan")
    evaluation = _section(tax, "evaluation")
    # Never render an attacker-provided gate.act as an actionable ACT.
    gate = recompute_advisory_gate(doc)["gate"]
    out["gate"] = gate
    out["broker_execution_allowed"] = False
    out["new_risk_authorized"] = False
    if doc.get("order_plan"):
        reevaluated = recompute_paper_screen(doc)
        out["execution_gate"] = reevaluated["execution_gate"]
        out["order_plan"] = reevaluated["order_plan"]
    if "asof" in doc:
        rendered_asof = _display(doc["asof"], "decision asof", limit=128)
    elif "asof" in book:
        rendered_asof = _display(book["asof"], "book asof", limit=128)
    else:
        rendered_asof = "unknown date"
    lines = [f"# RFA brief — {rendered_asof}", ""]
    lines.append(
        f"Regime: **{_display(regime.get('label', 'unknown'), 'regime label')}** "
        f"(governor {_pct(regime.get('scalar'))})"
    )
    lines.append(
        f"Book market value: **${_money(book.get('total_market_value'), 'total market value'):,.0f}**"
    )
    lines.append("")
    status = "ACT" if gate.get("act") else "HOLD"
    lines.append(f"Decision: **{status}** (research only; no trade authorization)")
    reasons = (
        gate.get("reason_codes")
        or proposal.get("reason_codes")
        or ["no_reason_recorded"]
    )
    lines.append("Reason codes: " + ", ".join(reasons))
    if "assets" in proposal or "weights" in proposal:
        assets = proposal.get("assets")
        weights = proposal.get("weights")
        if (
            not isinstance(assets, list)
            or not isinstance(weights, list)
            or len(assets) != len(weights)
            or len(assets) > 1000
        ):
            raise ValueError("invalid RFA brief candidate allocation fields")
        if assets:
            lines.append("")
            lines.append("## Candidate allocation")
            for asset, weight in zip(assets, weights):
                lines.append(
                    f"- {_display(asset, 'asset symbol', limit=128)}: {_pct(weight)}"
                )
        lines.append(f"- CVaR: {_pct(proposal.get('cvar'))}")
        lines.append(f"- Turnover: {_pct(proposal.get('turnover'))}")
    axioms_section = doc.get("axioms")
    if axioms_section:
        if not isinstance(axioms_section, dict):
            raise TypeError("RFA brief axioms section must be a mapping")
        checked = axioms_section.get("checked") or []
        violations = axioms_section.get("violations") or []
        if not isinstance(checked, list) or not isinstance(violations, list):
            raise TypeError("RFA brief axiom results must be lists")
        if len(checked) > 1000 or len(violations) > 1000:
            raise ValueError("RFA brief axiom results exceed limit")
        lines.extend(
            [
                "",
                "## Axioms",
                (f"Registry: **{_display(axioms_section.get('status', 'unknown'), 'axiom status')}**"
                f" · {len(checked)} checks run · {len(violations)} violations"),
            ]
        )
        for item in violations:
            if not isinstance(item, dict):
                raise TypeError("RFA brief axiom violation must be a mapping")
            lines.append(
                f"- {_display(item.get('severity'), 'axiom severity', limit=32).upper()} "
                f"{_display(item.get('id'), 'axiom id', limit=128)}: "
                f"{_display(item.get('title'), 'axiom title')} "
                f"({_display(item.get('detail'), 'axiom detail')})"
            )
        unenforced = _display_list(axioms_section.get("unenforced") or [], "unenforced axioms")
        if unenforced:
            lines.append("Declared but not enforced yet: " + ", ".join(unenforced))
        advisory = axioms_section.get("advisory") or []
        if not isinstance(advisory, list) or len(advisory) > 1000:
            raise ValueError("invalid RFA brief advisory axioms")
        if advisory:
            lines.append(
                "Candidates (not binding): "
                + ", ".join(
                    _display(a.get("id") if isinstance(a, dict) else None, "axiom id", limit=128)
                    for a in advisory
                )
            )
        validation = axioms_section.get("validation") or {}
        if not isinstance(validation, dict):
            raise TypeError("RFA brief axiom validation must be a mapping")
        for error in _display_list(validation.get("errors") or [], "axiom registry errors"):
            lines.append(f"- REGISTRY ERROR: {error}")
    if tax:
        lines.append("")
        lines.append("## Taxes and costs")
        lines.append(
            f"- Tax layer: **{_display(tax.get('status', 'unknown'), 'tax status')}**"
        )
        if evaluation:
            lines.append(
                f"- Estimated tax: **${_money(evaluation.get('estimated_tax'), 'estimated tax'):,.0f}**"
            )
            lines.append(
                f"- Estimated trading cost: **${_money(evaluation.get('estimated_trading_cost'), 'trading cost'):,.0f}**"
            )
            lines.append(
                f"- Estimated all-in cost: **${_money(evaluation.get('estimated_all_in_cost'), 'all-in cost'):,.0f}**"
            )
        if "sell_blocked_tickers" in tax:
            blocked = _display_list(tax["sell_blocked_tickers"], "blocked sales")
        elif "blocked_sales" in evaluation:
            blocked = _display_list(evaluation["blocked_sales"], "blocked sales")
        else:
            blocked = []
        if blocked:
            lines.append("- Sales blocked pending lots: **" + ", ".join(blocked) + "**")
        confirmations = (
            _display_list(tax["inputs_to_confirm"], "tax confirmation")
            if "inputs_to_confirm" in tax
            else []
        )
        if confirmations:
            lines.append("- Inputs to confirm: **" + "; ".join(confirmations) + "**")
    # Display only independently reconstructed order intents. A malicious
    # plan may omit required display fields or impersonate a valid ladder.
    if plan:
        lines.extend(
            [
                "",
                "## Paper-only limit-order plan",
                f"Order status: {_display(plan.get('status', 'unknown'), 'order status')}",
            ]
        )
        xgate = out.get("execution_gate") or {}
        if not xgate.get("paper_plan_valid"):
            lines.append("Unverified paper order intents suppressed.")
        for item in (plan.get("orders") or []) if xgate.get("paper_plan_valid") else []:
            account = (
                f" in {_display(item['account'], 'order account', limit=64)}"
                if item.get("account") is not None
                else ""
            )
            lines.append(
                f"- {_display(item['side'], 'order side', limit=32)} "
                f"{item['quantity']:g} {_display(item['symbol'], 'order symbol', limit=128)}{account} "
                f"limit ${item['limit_price']:,.2f} "
                f"(window {item['window_hours']}h; "
                f"{_display(item['model'], 'order model')}; "
                "fill probability not validated)"
            )
        blocked_orders = plan.get("blocked", [])
        if not isinstance(blocked_orders, list):
            raise TypeError("RFA brief blocked orders must be a list")
        if len(blocked_orders) > 1000:
            raise ValueError("RFA brief blocked orders exceed limit")
        for item in blocked_orders:
            if not isinstance(item, dict):
                raise TypeError("RFA brief blocked order entry must be a mapping")
            lines.append(
                f"- BLOCKED {_display(item.get('symbol'), 'blocked symbol', limit=128)}: "
                f"{_display(item.get('reason_code'), 'blocked reason')}"
            )
        unplaced_orders = plan.get("account_unplaced") or []
        if not isinstance(unplaced_orders, list):
            raise TypeError("RFA brief unplaced orders must be a list")
        if len(unplaced_orders) > 1000:
            raise ValueError("RFA brief unplaced orders exceed limit")
        for item in unplaced_orders:
            if not isinstance(item, dict):
                raise TypeError("RFA brief unplaced order entry must be a mapping")
            lines.append(
                f"- NOT PLACED {_display(item.get('ticker'), 'unplaced symbol', limit=128)} "
                f"{_display(item.get('side'), 'unplaced side', limit=32)}: "
                f"{_display(item.get('reason_code'), 'unplaced reason')}"
            )
        lines.append(
            "Paper safety: "
            + ("PASS" if xgate.get("paper_plan_valid") else "NOT READY")
        )
        lines.append("No live broker orders are permitted.")
    out["brief"] = {
        "format": "markdown",
        "text": "\n".join(lines) + "\n",
        "reason_codes": reasons,
    }
    return out
