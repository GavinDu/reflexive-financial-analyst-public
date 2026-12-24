"""Deterministic annual tax engine: federal, NIIT, payroll/SE, QBI, New Jersey.

Everything is a pure function of ``TaxInputs`` and a ``Law`` object. Incremental
(marginal) taxes are computed as ``tax(base + delta) - tax(base)`` so every
interaction (bracket stacking, NIIT threshold, QBI phase-out, SALT cap) is
captured instead of approximated by a single marginal rate.

Scope and known simplifications (also listed in docs/TAX_AND_COSTS.md):
  * Filing statuses: single and married filing jointly.
  * Capital gain netting follows Schedule D ordering; unrecaptured section 1250
    gain, section 1256 contracts and AMT are not modelled.
  * Business income is one sole-proprietor/single-member LLC (Schedule C).
  * NJ 2026 schedule equals the 2025 schedule until NJ publishes otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from .law import Law, bracket_tax, marginal_bracket_rate

try:
    import rfa_core_native as _native
except ImportError:  # pragma: no cover
    _native = None


@dataclass(frozen=True)
class TaxInputs:
    filing_status: str = "single"
    wages: float = 0.0  # gross Medicare wages incl. 401(k) deferrals
    pretax_401k: float = 0.0
    interest_taxable: float = 0.0  # bank / corporate interest (NJ taxable)
    interest_treasury: float = 0.0  # US Treasury interest (federal taxable, NJ exempt)
    qualified_dividends: float = 0.0
    ordinary_dividends: float = 0.0
    st_gain: float = 0.0  # realized this year; negative = loss
    lt_gain: float = 0.0  # general long-term gain (equities, crypto)
    lt_collectible: float = 0.0  # long-term collectibles (physical-gold trusts)
    carry_st: float = 0.0  # prior-year capital loss carryforwards (positive numbers)
    carry_lt: float = 0.0
    business_profit: float = 0.0  # net profit of the planned services LLC
    business_sstb: bool = True  # specified service trade or business
    business_w2_wages: float = 0.0
    business_ubia: float = 0.0
    itemized_mortgage_interest: float = 0.0
    itemized_property_tax: float = 0.0
    itemized_other: float = 0.0
    itemizing_inputs_given: bool = False
    nj_property_tax_deduction: float = 0.0
    nj_other_deductions: float = 0.0

    def plus(self, **delta: float) -> TaxInputs:
        return replace(self, **{k: getattr(self, k) + v for k, v in delta.items()})


def net_capital(
    st: float,
    lt28: float,
    ltg: float,
    limit: float,
    carry_st: float = 0.0,
    carry_lt: float = 0.0,
) -> dict[str, float]:
    """Schedule D style netting.

    Returns the ordinary-taxed short-term gain, the 28%-group gain, the
    0/15/20%-group gain, the ordinary-income deduction for a net loss (capped at
    ``limit``) and the carryforwards that remain.
    """
    st = st - carry_st
    ltg = ltg - carry_lt
    x, y = lt28, ltg
    tot = x + y
    lt_loss = 0.0
    if tot >= 0:
        if x < 0:
            x, y = 0.0, tot
        elif y < 0:
            x, y = tot, 0.0
    else:
        lt_loss, x, y = -tot, 0.0, 0.0

    st_loss = 0.0
    net_st = st
    if lt_loss > 0 and st > 0:
        net_st = st - lt_loss
        if net_st >= 0:
            lt_loss = 0.0
        else:
            lt_loss, net_st = -net_st, 0.0
        # st <= 0: both pools are losses and stay separate
    if net_st < 0:
        st_loss = -net_st
        net_st = 0.0
        need = st_loss
        for attr in ("x", "y"):
            gain = x if attr == "x" else y
            used = min(gain, need)
            if attr == "x":
                x -= used
            else:
                y -= used
            need -= used
        st_loss = need  # remaining short-term loss after offsetting LT gains

    loss_total = st_loss + lt_loss
    deduction = min(loss_total, limit)
    use_st = min(st_loss, deduction)
    use_lt = deduction - use_st
    return {
        "ordinary_gain": net_st,
        "gain_28": x,
        "gain_pref": y,
        "loss_deduction": deduction,
        "carry_st_out": st_loss - use_st,
        "carry_lt_out": lt_loss - use_lt,
        "net_gain": net_st + x + y - deduction,
    }


_NET_CAPITAL_KEYS = (
    "ordinary_gain",
    "gain_28",
    "gain_pref",
    "loss_deduction",
    "carry_st_out",
    "carry_lt_out",
    "net_gain",
)


def net_capital_native(
    st: float,
    lt28: float,
    ltg: float,
    limit: float,
    carry_st: float = 0.0,
    carry_lt: float = 0.0,
) -> dict[str, float]:
    if _native is None:
        return net_capital(st, lt28, ltg, limit, carry_st=carry_st, carry_lt=carry_lt)
    vals = _native.net_capital(
        float(st),
        float(lt28),
        float(ltg),
        float(limit),
        float(carry_st),
        float(carry_lt),
    )
    return dict(zip(_NET_CAPITAL_KEYS, (float(v) for v in vals), strict=True))


def qbi_deduction(
    qbi: float,
    taxable_before_qbi: float,
    net_capital_gain: float,
    status: str,
    sstb: bool,
    w2_wages: float,
    ubia: float,
    law: Law,
) -> float:
    """Section 199A deduction for one business (IRC 199A(b)), 2026 phase-in."""
    q = law.fed["qbi"]
    if qbi <= 0:
        return 0.0
    ti = taxable_before_qbi
    rate = q["rate"]
    cap = rate * max(0.0, ti - net_capital_gain)
    thr, rng = q["threshold"][status], q["phase_range"][status]
    if ti <= thr:
        return min(rate * qbi, cap)
    frac = min(1.0, (ti - thr) / rng)
    if sstb:
        applicable = 1.0 - frac
        qbi_a, w2_a, ubia_a = qbi * applicable, w2_wages * applicable, ubia * applicable
    else:
        qbi_a, w2_a, ubia_a = qbi, w2_wages, ubia
    tentative = rate * qbi_a
    wage_limit = max(
        q["wage_limit_pct"] * w2_a,
        q["wage_limit_alt_pct"] * w2_a + q["ubia_pct"] * ubia_a,
    )
    if ti >= thr + rng:
        ded = min(tentative, wage_limit)
    else:
        ded = tentative - frac * max(0.0, tentative - wage_limit)
    return min(ded, cap)


def _nj_tax(inp: TaxInputs, law: Law) -> dict[str, float]:
    nj = law.nj
    gains = max(
        0.0, inp.st_gain + inp.lt_gain + inp.lt_collectible
    )  # no loss carryover, no cross-category offset
    biz = max(0.0, inp.business_profit)
    treasury = 0.0 if nj["exempt_us_obligation_interest"] else inp.interest_treasury
    gross = (
        inp.wages
        + inp.interest_taxable
        + treasury
        + inp.qualified_dividends
        + inp.ordinary_dividends
        + gains
        + biz
    )
    exemptions = nj["personal_exemption"] * (2 if inp.filing_status == "mfj" else 1)
    taxable = max(
        0.0,
        gross - exemptions - inp.nj_property_tax_deduction - inp.nj_other_deductions,
    )
    schedule = nj["brackets"][inp.filing_status]
    return {
        "gross": gross,
        "taxable": taxable,
        "tax": bracket_tax(schedule, taxable),
        "marginal_rate": marginal_bracket_rate(schedule, taxable),
    }


def compute_tax(inp: TaxInputs, law: Law) -> dict[str, Any]:
    """Full annual computation. All amounts are annual USD."""
    fs = law.check_status(inp.filing_status)
    fed = law.fed
    nj = _nj_tax(inp, law)

    # --- payroll (employee side) and self-employment ---
    ss_cap = fed["social_security"]["wage_base"]
    employee_ss = fed["social_security"]["employee_rate"] * min(inp.wages, ss_cap)
    employee_medicare = fed["medicare"]["employee_rate"] * inp.wages
    se = fed["self_employment"]
    net_se = max(0.0, inp.business_profit) * se["net_earnings_factor"]
    ss_room = max(0.0, ss_cap - inp.wages)  # W-2 wages consume the SS wage base first
    se_tax = (
        fed["social_security"]["self_employed_rate"] * min(net_se, ss_room)
        + se["medicare_rate"] * net_se
    )
    half_se = 0.5 * se_tax if se["deduct_half_of_se_tax"] else 0.0
    add_thr = fed["medicare"]["additional_threshold"][fs]
    addl_medicare = fed["medicare"]["additional_rate"] * (
        max(0.0, inp.wages - add_thr) + max(0.0, net_se - max(0.0, add_thr - inp.wages))
    )

    # --- capital gains ---
    cg = net_capital(
        inp.st_gain,
        inp.lt_collectible,
        inp.lt_gain,
        fed["capital_loss_limit"],
        inp.carry_st,
        inp.carry_lt,
    )
    interest = inp.interest_taxable + inp.interest_treasury
    dividends = inp.qualified_dividends + inp.ordinary_dividends
    agi = (
        inp.wages
        - inp.pretax_401k
        + interest
        + dividends
        + cg["ordinary_gain"]
        + cg["gain_28"]
        + cg["gain_pref"]
        + inp.business_profit
        - half_se
        - cg["loss_deduction"]
    )

    # --- deduction: standard vs itemized (only if itemizing inputs were given) ---
    std = fed["standard_deduction"][fs]
    deduction, deduction_type, salt_deductible = std, "standard", 0.0
    if inp.itemizing_inputs_given:
        s = fed["salt"]
        cap = max(
            s["floor"],
            s["cap"] - s["phase_down_rate"] * max(0.0, agi - s["phase_down_start"]),
        )
        salt_deductible = min(inp.itemized_property_tax + nj["tax"], cap)
        itemized = inp.itemized_mortgage_interest + salt_deductible + inp.itemized_other
        if itemized > std:
            deduction, deduction_type = itemized, "itemized"
    ti_pre = max(0.0, agi - deduction)

    # --- QBI and taxable income ---
    net_cap_gain = cg["gain_pref"] + cg["gain_28"] + inp.qualified_dividends
    qbi_income = max(0.0, inp.business_profit - half_se)
    qbi = qbi_deduction(
        qbi_income,
        ti_pre,
        net_cap_gain,
        fs,
        inp.business_sstb,
        inp.business_w2_wages,
        inp.business_ubia,
        law,
    )
    taxable = max(0.0, ti_pre - qbi)

    # --- federal income tax with preferential stacking ---
    brackets = fed["ordinary_brackets"][fs]
    ancg = cg["gain_pref"] + inp.qualified_dividends
    g28 = cg["gain_28"]
    pref = min(ancg + g28, taxable)
    ancg_eff = min(ancg, pref)
    g28_eff = pref - ancg_eff
    base = taxable - pref
    t15 = fed["ltcg_thresholds"][fs]["rate15_over"]
    t20 = fed["ltcg_thresholds"][fs]["rate20_over"]
    lo, hi = base, base + ancg_eff
    zero_amt = max(0.0, min(hi, t15) - lo)
    twenty_amt = max(0.0, hi - max(lo, t20))
    fifteen_amt = ancg_eff - zero_amt - twenty_amt
    components = (
        bracket_tax(brackets, base)
        + 0.15 * fifteen_amt
        + 0.20 * twenty_amt
        + fed["collectibles_max_rate"] * g28_eff
    )
    income_tax = min(components, bracket_tax(brackets, taxable))

    # --- NIIT ---
    nii = max(0.0, interest + dividends + cg["net_gain"])
    niit = fed["niit"]["rate"] * min(nii, max(0.0, agi - fed["niit"]["threshold"][fs]))

    total = income_tax + niit + se_tax + addl_medicare + nj["tax"]
    return {
        "agi": agi,
        "deduction": deduction,
        "deduction_type": deduction_type,
        "salt_deductible": salt_deductible,
        "taxable_income": taxable,
        "qbi_deduction": qbi,
        "capital": cg,
        "federal_income_tax": income_tax,
        "federal_ordinary_marginal_rate": marginal_bracket_rate(brackets, taxable),
        "niit": niit,
        "self_employment_tax": se_tax,
        "additional_medicare": addl_medicare,
        "employee_ss": employee_ss,
        "employee_medicare": employee_medicare,
        "nj": nj,
        "nj_tax": nj["tax"],
        "total_variable_tax": total,
    }


COMPONENTS = (
    "federal_income_tax",
    "niit",
    "self_employment_tax",
    "additional_medicare",
    "nj_tax",
)


def incremental_tax(
    base: TaxInputs, delta: dict[str, float], law: Law
) -> dict[str, float]:
    """Tax added by ``delta`` on top of ``base``, split by component."""
    a = compute_tax(base, law)
    b = compute_tax(base.plus(**delta), law)
    out = {k: b[k] - a[k] for k in COMPONENTS}
    out["total"] = sum(out.values())
    return out


# income kinds -> TaxInputs field used when measuring a marginal rate
RATE_KINDS = {
    "ordinary_interest": "interest_taxable",
    "treasury_interest": "interest_treasury",
    "qualified_dividend": "qualified_dividends",
    "short_term_gain": "st_gain",
    "long_term_gain": "lt_gain",
    "collectible_gain": "lt_collectible",
    "business_profit": "business_profit",
}


def marginal_rates(
    base: TaxInputs, law: Law, step: float = 1000.0
) -> dict[str, dict[str, float]]:
    """Combined and per-component marginal rate for each income kind."""
    out: dict[str, dict[str, float]] = {}
    for kind, fld in RATE_KINDS.items():
        inc = incremental_tax(base, {fld: step}, law)
        out[kind] = {k: v / step for k, v in inc.items()}
    return out
