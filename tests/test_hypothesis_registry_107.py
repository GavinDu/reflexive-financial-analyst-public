"""Issue #107 Phase 0: resolvable, frozen hypothesis registry. Synthetic only."""

from __future__ import annotations

import pytest

from reflexive.research.approvals import ApproverPolicy
from reflexive.research.hypothesis_registry import (
    FactorMapping,
    Hypothesis,
    HypothesisCohort,
    ResolutionObservation,
    ResolutionRule,
    resolve,
)

WINDOW_END = "2027-01-31T23:59:59+00:00"
RESOLVE_BY = "2027-02-20T00:00:00+00:00"


def _rule(**overrides) -> ResolutionRule:
    fields = {
        "source_id": "bls",
        "observable": "us-cpi-yoy",
        "kind": "threshold",
        "comparator": ">=",
        "threshold": 3.0,
        "window_end": WINDOW_END,
        "resolve_by": RESOLVE_BY,
        "for_period": "2027-01",
    }
    fields.update(overrides)
    return ResolutionRule(**fields)


def _h(hid="cpi-above-3", **overrides) -> Hypothesis:
    fields = {
        "hypothesis_id": hid,
        "version": 1,
        "statement": "US CPI year-over-year for January 2027 is at or above 3.0 percent.",
        "resolution": _rule(),
        "factors": (
            FactorMapping(factor="inflation", direction=1, mapping_version="1"),
        ),
        "owner": "gavin",
        "created_at": "2026-12-14T10:00:00+00:00",
        "protocol_version": "p1",
    }
    fields.update(overrides)
    return Hypothesis(**fields)


def _obs(value=3.2, published="2027-02-12T13:30:00+00:00", **overrides):
    fields = {
        "source_id": "bls",
        "observable": "us-cpi-yoy",
        "published_at": published,
        "value": value,
        "for_period": "2027-01",
    }
    fields.update(overrides)
    return ResolutionObservation(**fields)


# -- admission -----------------------------------------------------------------


@pytest.mark.parametrize(
    "statement",
    [
        "US CPI will likely be at or above 3.0 percent in January 2027.",
        "US inflation rises significantly by the end of January 2027.",
        "US CPI might reach 3.0 percent or more in January 2027 data.",
    ],
)
def test_vague_statements_are_rejected(statement):
    with pytest.raises(ValueError, match="vague wording"):
        _h(statement=statement)


def test_threshold_rule_needs_comparator_threshold_and_deadline_after_window():
    with pytest.raises(ValueError, match="comparator and a threshold"):
        _rule(comparator=None)
    with pytest.raises(ValueError, match="finite"):
        _rule(threshold=float("nan"))
    with pytest.raises(ValueError, match="no comparator"):
        _rule(kind="occurs")
    with pytest.raises(ValueError, match="resolve_by must be after"):
        _rule(resolve_by=WINDOW_END)
    with pytest.raises(ValueError, match="explicit UTC offset"):
        _rule(window_end="2027-01-31T23:59:59")


def test_hindsight_registration_and_missing_factor_rejected():
    with pytest.raises(ValueError, match="before its outcome window ends"):
        _h(created_at="2027-02-01T00:00:00+00:00")
    with pytest.raises(ValueError):
        _h(factors=())
    dup = FactorMapping(factor="inflation", direction=1, mapping_version="1")
    with pytest.raises(ValueError, match="mapped twice"):
        _h(factors=(dup, dup))


def test_cohort_rejects_duplicates_overlaps_and_mixed_protocols():
    a = _h()
    with pytest.raises(ValueError, match="appears twice"):
        HypothesisCohort(protocol_version="p1", hypotheses=(a, a))
    complement = _h(
        "cpi-below-3",
        statement="US CPI year-over-year for January 2027 is below 3.0 percent.",
        resolution=_rule(comparator="<"),
    )
    with pytest.raises(ValueError, match="overlaps cpi-above-3"):
        HypothesisCohort(protocol_version="p1", hypotheses=(a, complement))
    with pytest.raises(ValueError, match="another protocol version"):
        HypothesisCohort(protocol_version="p2", hypotheses=(a,))


# -- freezing ------------------------------------------------------------------


def _cohort() -> HypothesisCohort:
    fed = _h(
        "fed-cut-march",
        statement="The FOMC lowers the federal funds target range at its March 2027 meeting.",
        resolution=_rule(
            source_id="federal-reserve",
            observable="fomc-target-cut",
            kind="occurs",
            comparator=None,
            threshold=None,
            window_end="2027-03-17T23:59:59+00:00",
            resolve_by="2027-03-18T23:59:59+00:00",
        ),
        factors=(FactorMapping(factor="rates", direction=-1, mapping_version="1"),),
    )
    return HypothesisCohort(protocol_version="p1", hypotheses=(_h(), fed))


def test_freeze_needs_an_independent_human_reviewer():
    cohort = _cohort()
    with pytest.raises(PermissionError, match="owns a hypothesis"):
        cohort.freeze(reviewer="Gavin", frozen_at="2026-12-15T00:00:00+00:00")
    with pytest.raises(PermissionError, match="automated actor"):
        cohort.freeze(
            reviewer="research-pipeline", frozen_at="2026-12-15T00:00:00+00:00"
        )
    with pytest.raises(PermissionError, match="allowlist"):
        cohort.freeze(
            reviewer="someone",
            frozen_at="2026-12-15T00:00:00+00:00",
            policy=ApproverPolicy(approvers=frozenset({"quant-reviewer"})),
        )
    frozen = cohort.freeze(
        reviewer="quant-reviewer", frozen_at="2026-12-15T00:00:00+00:00"
    )
    assert frozen.get("fed-cut-march").resolution.kind == "occurs"


def test_freeze_chronology():
    cohort = _cohort()
    with pytest.raises(ValueError, match="registered after the freeze"):
        cohort.freeze(reviewer="quant-reviewer", frozen_at="2026-12-14T09:00:00+00:00")
    with pytest.raises(ValueError, match="after an outcome window has ended"):
        cohort.freeze(reviewer="quant-reviewer", frozen_at="2027-02-01T00:00:00+00:00")


def test_frozen_cohort_is_immutable_and_tamper_evident():
    frozen = _cohort().freeze(
        reviewer="quant-reviewer", frozen_at="2026-12-15T00:00:00+00:00"
    )
    recorded = frozen.digest
    with pytest.raises(ValueError):
        frozen.cohort.hypotheses[0].statement = "edited"  # type: ignore[misc]
    raw = frozen.model_dump(mode="json")
    raw["cohort"]["hypotheses"][0]["resolution"]["threshold"] = 2.5
    tampered = type(frozen).model_validate(raw)
    with pytest.raises(ValueError, match="does not match"):
        tampered.verify(recorded)
    frozen.verify(recorded)
    # Order of hypotheses does not change the digest.
    reordered = _cohort().model_copy(
        update={"hypotheses": tuple(reversed(_cohort().hypotheses))}
    )
    assert reordered.digest == _cohort().digest


def test_later_hypotheses_go_to_a_successor_never_a_backfill():
    frozen = _cohort().freeze(
        reviewer="quant-reviewer", frozen_at="2026-12-15T00:00:00+00:00"
    )
    late = _h(
        "unemployment-above-4-5",
        statement="US unemployment rate for January 2027 is above 4.5 percent.",
        resolution=_rule(observable="us-unemployment", comparator=">", threshold=4.5),
        created_at="2026-12-20T00:00:00+00:00",
        protocol_version="p2",
    )
    with pytest.raises(ValueError, match="new protocol version"):
        frozen.successor("p1", [late])
    with pytest.raises(ValueError, match="already frozen"):
        frozen.successor("p2", [_h(protocol_version="p2")])
    successor = frozen.successor("p2", [late])
    assert [h.hypothesis_id for h in successor.hypotheses] == ["unemployment-above-4-5"]
    assert len(frozen.cohort.hypotheses) == 2


# -- resolution ----------------------------------------------------------------


ASOF = "2027-02-21T00:00:00+00:00"


def test_resolves_from_first_release_and_is_order_independent():
    h = _h()
    releases = [
        _obs(3.2),
        _obs(2.9, published="2027-03-12T13:30:00+00:00", revision=1),  # later revision
        _obs(2.0, source_id="other-source"),
        _obs(2.0, observable="us-core-cpi-yoy"),
    ]
    first = resolve(h, releases, asof=ASOF)
    assert (first.status, first.reason) == ("true", "first_release")
    assert resolve(h, list(reversed(releases)), asof=ASOF) == first
    assert resolve(h, [_obs(2.9)], asof=ASOF).status == "false"


def test_pending_before_deadline_then_void():
    h = _h()
    assert resolve(h, [], asof="2027-02-10T00:00:00+00:00").status == "pending"
    assert resolve(h, [], asof=ASOF).reason == "no_first_release_by_deadline"


def test_release_known_only_after_cutoff_does_not_resolve_early():
    h = _h()
    res = resolve(h, [_obs(3.2)], asof="2027-02-12T13:00:00+00:00")
    assert res.status == "pending"


def test_releases_outside_window_or_after_deadline_are_ignored():
    h = _h()
    early = _obs(3.2, published="2027-01-15T13:30:00+00:00")  # before the window closed
    late = _obs(3.2, published="2027-02-25T13:30:00+00:00")  # after resolve_by
    assert resolve(h, [early, late], asof="2027-03-01T00:00:00+00:00").status == "void"


def test_conflicting_first_releases_void_the_hypothesis():
    h = _h()
    res = resolve(h, [_obs(3.2), _obs(2.8)], asof=ASOF)
    assert (res.status, res.reason) == ("void", "conflicting_first_release")


def test_occurs_rule_needs_a_boolean_release():
    h = _cohort().hypotheses[1]
    yes = _obs(
        True,
        source_id="federal-reserve",
        observable="fomc-target-cut",
        published="2027-03-18T18:00:00+00:00",
    )
    assert resolve(h, [yes], asof="2027-03-19T00:00:00+00:00").status == "true"
    numeric = yes.model_copy(update={"value": 0.25})
    res = resolve(h, [numeric], asof="2027-03-19T00:00:00+00:00")
    assert (res.status, res.reason) == ("void", "release_does_not_fit_rule")


def test_timezone_boundary_uses_utc_instants():
    h = _h()
    # 2027-01-31 20:00 in New York is 2027-02-01 01:00 UTC: after the window closed.
    ny_evening = _obs(3.4, published="2027-01-31T20:00:00-05:00")
    assert resolve(h, [ny_evening], asof=ASOF).status == "true"
    # 18:00 New York is 23:00 UTC: still inside the window, so it is not a resolution.
    ny_afternoon = _obs(3.4, published="2027-01-31T18:00:00-05:00")
    assert resolve(h, [ny_afternoon], asof=ASOF).status == "void"


# -- which day or period a figure is for ---------------------------------------


def test_a_figure_for_another_day_or_for_no_named_day_does_not_count():
    early = "2027-02-01T09:00:00+00:00"
    for wrong in ("2026-12", None):
        other = _obs(2.0, published=early, for_period=wrong)
        assert resolve(_h(), [other], asof=early).status == "pending"
        assert resolve(_h(), [other, _obs(3.2)], asof=RESOLVE_BY).status == "true"


def test_a_new_rule_must_name_its_period_and_a_version_1_rule_has_none():
    with pytest.raises(ValueError, match="must name the day or period"):
        _h(resolution=_rule(for_period=None))
    with pytest.raises(ValueError, match="version 1 rules"):
        _h(schema_version="rfa/public-belief-hypothesis/1")
    old = _h(
        resolution=_rule(for_period=None),
        schema_version="rfa/public-belief-hypothesis/1",
    )
    assert resolve(old, [_obs(for_period=None)], asof=RESOLVE_BY).status == "true"


def test_zero_and_minus_zero_are_the_same_figure():
    copies = [_obs(0.0), _obs(-0.0)]
    assert resolve(_h(), copies, asof=RESOLVE_BY).status == "false"
