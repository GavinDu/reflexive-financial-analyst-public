"""Idea discovery: contracts, repeats, ranking, the count of tries, the first batch."""

from __future__ import annotations

import ast
import json
from datetime import date
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest
from pydantic import ValidationError

from reflexive.ideas import (
    SOURCES,
    Claim,
    DiscoveryPolicy,
    IdeaBatch,
    IdeaRecord,
    Origin,
    Recipe,
    TryArchive,
    TryRecord,
    count_tries,
    groups_of_tries,
    merge_same_ideas,
    screen_batch,
    similarity,
    source,
    tries_from_events,
)
from reflexive.ideas.__main__ import main
from reflexive.ideas.contracts import normalize_ref
from reflexive.ideas.rank import sharpe_needed, size_idea
from reflexive.ideas.schemas import export_json_schemas
from reflexive.ideas.vocabulary import ALIASES, SIGNALS
from reflexive.research.papers.fates import FatePolicy
from reflexive.research.registry import Registry
from reflexive.research.selection_bias import (
    deflated_sharpe_ratio,
    trial_sharpe_variance,
)

REPO = Path(__file__).resolve().parents[1]
BATCH = REPO / "research" / "ideas" / "batch-2026-12-23.json"
TRIES = REPO / "research" / "ideas" / "tries-to-2026-12-22.json"
ASOF = date(2026, 12, 23)


def _origin(**kw) -> Origin:
    return Origin(**{"source_id": "working-papers", "kind": "working_paper",
                     "ref": "https://www.nber.org/papers/w11111", "title": "A paper",
                     "first_public_at": "2005-01-01", "version_date": "2006-06-30",
                     "data_end": "2004-12-31", "terms": "allowed", **kw})


def _recipe(**kw) -> Recipe:
    return Recipe(**{"signal": "own-past-return", "inputs": ("daily-prices",),
                     "assets": ("us-equity-index",), "form": "long_short",
                     "holding_days": 21, **kw})


def _idea(idea_id="idea-a", **kw) -> IdeaRecord:
    return IdeaRecord(**{
        "idea_id": idea_id, "name": f"Idea {idea_id}", "direction": "older_research",
        "origins": (_origin(),),
        "claim": Claim(statement="It earns a return.", sharpe_gross=1.6,
                       annual_volatility=0.1, annual_turnover=4.0),
        "recipe": _recipe(), "who_pays": "somebody slow", "proposed_by": "human",
        "proposed_at": "2026-12-23", **kw})


def _try(try_id="t1", **kw) -> TryRecord:
    return TryRecord(**{"try_id": try_id, "tried_at": "2026-12-24",
                        "source_id": "working-papers", "direction": "older_research",
                        "recipe": _recipe(assets=("bitcoin",)), "seen_in": "quick_look", **kw})


def _screen(ideas, **kw):
    return screen_batch(ideas, **{"asof": ASOF, "tries": (), "available_data": ("daily-prices",),
                                  **kw})


# -- the clean date -----------------------------------------------------------

def test_clean_date_is_the_latest_of_data_publication_and_results_seen():
    assert _origin().clean_from() == date(2006, 6, 30)
    assert _origin(data_end="2006-12-31").clean_from() == date(2006, 12, 31)
    assert _origin(results_seen_through="2019-05-01").clean_from() == date(2019, 5, 1)


def test_later_results_we_saw_reach_the_pipelines_own_holdout_rule():
    idea = _idea(origins=(_origin(results_seen_through="2019-05-01", content_sha256="a" * 64),))
    ref = idea.to_ref(retrieved_at="2026-12-23T00:00:00+00:00")
    assert ref.holdout_start() == date(2019, 5, 1) == idea.clean_from()


def test_an_idea_cannot_go_to_a_test_without_the_text_or_clear_terms():
    with pytest.raises(ValueError, match="hashed"):
        _idea().to_ref(retrieved_at="2026-12-23T00:00:00+00:00")
    unclear = _idea(origins=(_origin(terms="unclear", content_sha256="a" * 64),))
    with pytest.raises(ValueError, match="terms"):
        unclear.to_ref(retrieved_at="2026-12-23T00:00:00+00:00")


def test_a_source_that_is_not_a_paper_enters_the_same_pipeline():
    o = _origin(kind="filing", source_id="company-reports", content_sha256="b" * 64)
    assert _idea(origins=(o,)).to_ref(retrieved_at="2026-12-23T00:00:00+00:00").source == "filing"


def test_origin_checks():
    with pytest.raises(ValidationError, match="older than"):
        _origin(version_date="2004-01-01")
    with pytest.raises(ValidationError, match="data_end is missing"):
        _origin(data_end=None)
    assert _origin(data_end=None, not_checked=("sample period",)).data_end is None


def test_ai_may_propose_but_only_from_another_source():
    ai = _origin(kind="ai_proposal", source_id="ai-agents", ref="run-7", data_end=None)
    with pytest.raises(ValidationError, match="at least one other source"):
        _idea(proposed_by="llm", origins=(ai,))
    assert _idea(proposed_by="llm", origins=(ai, _origin())).proposed_by == "llm"


# -- repeats --------------------------------------------------------------------

def test_wording_ticker_and_settings_do_not_make_a_new_idea():
    a = _recipe(signal="time series momentum", instruments=("SPY",), params={"months": 12})
    b = _recipe(signal="Trend_Following", instruments=("ivv",), params={"months": 9},
                holding_days=20)
    assert a.signal == b.signal == "own-past-return"
    assert a.recipe_key() == b.recipe_key() and a.variant_key() != b.variant_key()
    assert similarity(a, b) == 1.0


@pytest.mark.parametrize("change", [
    {"signal": "turn-of-month"}, {"assets": ("gold",)}, {"form": "sizing"},
    {"holding_days": 1}, {"inputs": ("daily-prices", "vix")},
])
def test_a_different_input_rule_asset_form_or_holding_period_is_a_new_idea(change):
    assert _recipe().recipe_key() != _recipe(**change).recipe_key()
    assert similarity(_recipe(), _recipe(**change)) < 1.0


def test_unknown_terms_are_refused_not_guessed():
    with pytest.raises(ValidationError, match="unknown signal"):
        _recipe(signal="secret sauce")
    with pytest.raises(ValidationError, match="unknown assets"):
        _recipe(assets=("tulips",))
    assert set(ALIASES.values()) <= set(SIGNALS) and not set(ALIASES) & set(SIGNALS)


@pytest.mark.parametrize(("a", "b"), [
    ("https://arxiv.org/abs/2611.01234v1", "arXiv:2611.01234v3"),
    ("https://www.nber.org/papers/w33554",
     "https://www.nber.org/system/files/working_papers/w33554/w33554.pdf"),
    ("https://doi.org/10.1016/J.X.2011.1", "doi:10.1016/j.x.2011.1"),
    ("http://www.example.org/paper/", "https://example.org/paper"),
])
def test_copies_of_one_document_have_one_spelling(a, b):
    assert normalize_ref(a) == normalize_ref(b)


def test_a_joined_idea_keeps_the_earliest_public_and_latest_clean_date():
    old = _idea("old", origins=(_origin(first_public_at="2001-01-01"),))
    new = _idea("new", origins=(_origin(ref="other", version_date="2015-01-01"),), famous=True)
    (one,), joined = merge_same_ideas([old, new])
    assert joined == {"old": ("new",)} and one.famous
    assert one.first_public() == date(2001, 1, 1) and one.clean_from() == date(2015, 1, 1)


def test_joining_keeps_the_later_clean_date_of_a_newer_version_of_one_paper():
    v1, v2 = _origin(), _origin(version_date="2018-01-01")
    (one,), _ = merge_same_ideas([_idea("a", origins=(v1,)), _idea("b", origins=(v2,))])
    assert one.clean_from() == date(2018, 1, 1)


def test_one_paper_can_hold_two_ideas_and_the_screen_says_so():
    s = _screen([_idea("a"), _idea("b", recipe=_recipe(signal="turn-of-month"))])
    assert len(s.ideas) == 2 and s.same_document == (("a", "b"),)


def test_same_returns_make_one_group_in_either_direction():
    rng = np.random.default_rng(0)
    days = [f"2020-{m:02d}-{d:02d}" for m in range(1, 7) for d in range(1, 29)]
    x, z = rng.normal(size=len(days)), rng.normal(size=len(days))
    signals = ("own-past-return", "turn-of-month", "bond-carry", "risk-parity")
    tries = [_try(f"t{i}", recipe=_recipe(signal=s)) for i, s in enumerate(signals)]
    returns = {"t0": x, "t1": x + 0.1 * z, "t2": -x, "t3": z}
    returns = {k: dict(zip(days, map(float, v), strict=True)) for k, v in returns.items()}
    assert groups_of_tries(tries) == [("t0",), ("t1",), ("t2",), ("t3",)]
    assert groups_of_tries(tries, returns) == [("t0", "t1", "t2"), ("t3",)]
    few = {k: dict(list(v.items())[:30]) for k, v in returns.items()}
    assert len(groups_of_tries(tries, few)) == 4  # too few shared days: counted in full


# -- the count of tries and the limit --------------------------------------------

def test_the_limit_is_one_number_and_splits_by_share():
    assert DiscoveryPolicy().quotas() == {
        "older_research": 5, "forced_flows": 3, "positioning_macro": 3, "spare": 1}
    for limit in (1, 2, 7, 12, 20, 33):
        assert sum(DiscoveryPolicy(quarterly_limit=limit).quotas().values()) == limit


def test_earlier_tries_raise_the_bar_but_do_not_use_up_the_limit():
    old = [_try(f"o{i}", tried_at="2026-12-22") for i in range(3)]
    c = count_tries([*old, _try("n")], asof=date(2026, 12, 31))
    assert c.strict == 4 and c.used["older_research"] == 1 and c.left["older_research"] == 4
    assert count_tries([*old, _try("n")], asof=date(2027, 1, 4)).left["older_research"] == 5


def test_ledger_counts_every_look_once(tmp_path):
    reg = Registry(tmp_path)
    c = reg.register("x", "strategy", "reflexive.core.strategies.strategy_weekly_trend")
    assert reg.trial_count() == 1
    reg.record_try(_try("quick").model_dump(mode="json"))
    reg.record_try(_try("same", candidate_id=c.id, seen_in="pipeline_run").model_dump(mode="json"))
    assert reg.trial_count() == 2  # the second one is the registered candidate
    with pytest.raises(ValueError, match="already"):
        reg.record_try(_try("quick").model_dump(mode="json"))
    with pytest.raises(ValueError, match="try_id"):
        reg.record_try({})
    tries, unlabelled = tries_from_events(reg.trial_events())
    assert [t.try_id for t in tries] == ["quick", "same"] and unlabelled == 0
    assert count_tries(tries, asof=ASOF.replace(day=31),
                       unlabelled=unlabelled).strict == reg.trial_count()


def test_a_recorded_try_does_not_feed_its_sharpe_to_the_pass_rule(tmp_path):
    reg = Registry(tmp_path)
    reg.record_try(_try(net_sharpe=-1.8).model_dump(mode="json"))
    assert reg.trial_sharpes() == []


# -- ranking ------------------------------------------------------------------------

@pytest.mark.parametrize(("years", "n"), [(2, 14), (10, 14), (20, 62)])
def test_needed_sharpe_is_what_the_repos_own_rule_asks_for(years, n):
    days = years * 252
    need = sharpe_needed(years, n)
    var = trial_sharpe_variance([], days)
    q = np.array([NormalDist().inv_cdf((i + 0.5) / days) for i in range(days)])
    q /= q.std(ddof=1)

    def dsr(s: float) -> float:
        return deflated_sharpe_ratio(q + s / 252**0.5, n, var)["dsr"]

    assert dsr(need + 0.02) >= FatePolicy().dsr_min > dsr(need - 0.02)


def test_all_the_clean_years_count_and_more_tries_raise_the_bar():
    short = _idea(origins=(_origin(version_date="2016-12-23"),))
    long = _idea(origins=(_origin(version_date="2006-12-23"),))
    a, b = (size_idea(i, asof=ASOF, n_tries=14) for i in (short, long))
    assert b.clean_years > 19 and b.pass_chance > 2 * a.pass_chance
    assert size_idea(long, asof=ASOF, n_tries=62).pass_chance < b.pass_chance


def test_claims_are_cut_by_kind_of_source():
    def gross(source_id: str) -> float:
        o = _origin(source_id=source_id)
        return size_idea(_idea(origins=(o,)), asof=ASOF, n_tries=1).expected_sharpe_gross
    assert gross("working-papers") == pytest.approx(0.8)
    assert gross("bank-indexes") == pytest.approx(0.4)
    assert gross("social-media") == DiscoveryPolicy().unsized_sharpe  # the size is ignored


def test_index_additions_only_use_the_last_ten_years():
    o = _origin(source_id="index-additions")
    assert size_idea(_idea(origins=(o,)), asof=ASOF, n_tries=1).clean_from == "2016-12-23"


def test_leaving_out_the_gain_over_holding_the_assets_never_helps():
    def chance(active) -> float:
        c = Claim(statement="It earns a return.", sharpe_gross=1.6, active_sharpe_gross=active,
                  annual_volatility=0.1, annual_turnover=4.0)
        i = _idea(claim=c, recipe=_recipe(form="long_only_timing"))
        return size_idea(i, asof=ASOF, n_tries=14).pass_chance
    assert chance(None) < chance(1.0)


# -- the screen ----------------------------------------------------------------------

def test_gates():
    ok = _idea("ok")
    s = {i.idea_id: i for i in _screen([
        ok,
        _idea("no-terms", origins=(_origin(terms="forbidden"),), recipe=_recipe(signal="bond-carry")),
        _idea("no-data", recipe=_recipe(inputs=("futures-positions",))),
        _idea("costly", recipe=_recipe(holding_days=1), claim=Claim(
            statement="Trades far too much.", sharpe_gross=1.0, annual_volatility=0.1,
            annual_turnover=200.0)),
        _idea("too-new", recipe=_recipe(signal="risk-parity"),
              origins=(_origin(version_date="2026-06-01"),)),
    ]).ideas}
    assert s["ok"].outcome == "test_now"
    assert (s["no-terms"].outcome, s["no-terms"].reasons) == ("drop", ("TERMS_FORBID_USE",))
    assert s["no-data"].outcome == "shelve" and s["no-data"].missing_data == ("futures-positions",)
    assert s["costly"].reasons == ("GAIN_UNDER_TWICE_COST",)
    assert s["too-new"].reasons == ("TOO_LITTLE_CLEAN_HISTORY",)


def test_a_tested_idea_is_dropped_and_a_relative_is_marked_down():
    done = _try("done", recipe=_recipe(signal="tsmom", params={"months": 6}))
    s = {i.idea_id: i for i in _screen(
        [_idea("same"), _idea("cousin", recipe=_recipe(signal="relative-strength")),
         _idea("other", recipe=_recipe(signal="bond-carry", assets=("us-treasuries",)))],
        tries=[done.model_copy(update={"tried_at": "2026-12-22"})]).ideas}
    assert s["same"].reasons == ("REPEATS_A_TESTED_IDEA",) and s["same"].score == 0
    assert s["same"].nearest == "tried:done"
    assert 0 < s["cousin"].different < s["other"].different <= 1


def test_the_book_counts_as_known():
    book = {"main": _recipe(signal="relative-strength")}
    alone, beside = _screen([_idea()]), _screen([_idea()], book=book)
    assert not alone.book_compared and beside.book_compared
    assert beside.ideas[0].score < alone.ideas[0].score
    assert beside.ideas[0].nearest == "book:main"


def test_a_direction_cannot_use_more_than_its_share():
    names = [s for s in SIGNALS if SIGNALS[s] in ("trend", "calendar", "macro", "reversal")][:8]
    s = _screen([_idea(n, recipe=_recipe(signal=n)) for n in names])
    out = [i.outcome for i in s.ideas]
    assert out.count("test_now") == 5 and out.count("next_quarter") == 3
    top = [i.score for i in s.ideas if i.outcome == "test_now"]
    assert min(top) >= max(i.score for i in s.ideas if i.outcome == "next_quarter")
    more = _screen([_idea(n, recipe=_recipe(signal=n)) for n in names],
                   policy=DiscoveryPolicy(quarterly_limit=24))
    assert sum(i.outcome == "test_now" for i in more.ideas) == 8


def test_needing_more_tries_lowers_the_score():
    one, four = (_screen([_idea(tries_needed=n)]).ideas[0].score for n in (1, 4))
    assert four < one / 3


def test_the_screen_is_deterministic_and_changes_nothing():
    a, b = _screen([_idea("a")]), _screen([_idea("a")])
    assert a == b and a.live_effect is False and a.returns_were_read is False
    assert _screen([_idea("b")]).manifest_sha256 != a.manifest_sha256


def test_ideas_and_tries_from_the_future_are_refused():
    with pytest.raises(ValueError, match="dated after"):
        _screen([_idea()], asof=date(2026, 12, 1))
    with pytest.raises(ValueError, match="dated after"):
        _screen([_idea()], tries=[_try(tried_at="2027-01-01")])


# -- published files -------------------------------------------------------------------

def test_the_source_list_has_all_41_with_a_known_call():
    assert len(SOURCES) == 41
    with pytest.raises(ValueError, match="unknown source"):
        source("a-friend")


def test_published_json_schemas_match_models():
    published = REPO / "schemas" / "idea-discovery"
    expected = export_json_schemas()
    assert sorted(p.name for p in published.glob("*.json")) == sorted(expected)
    for name, schema in expected.items():
        on_disk = json.loads((published / name).read_text(encoding="utf-8"))
        assert on_disk == json.loads(json.dumps(schema)), f"{name} is stale"


def test_the_first_batch_loads_screens_and_matches_the_written_summary(capsys):
    batch = IdeaBatch.model_validate_json(BATCH.read_text(encoding="utf-8"))
    tries = TryArchive.model_validate_json(TRIES.read_text(encoding="utf-8")).tries
    assert len(tries) == 14 and len(batch.ideas) == 15
    for i in batch.ideas:
        assert all(source(o.source_id) for o in i.origins)
    assert main([str(BATCH), "--tries", str(TRIES)]) == 0
    printed = capsys.readouterr().out
    doc = (REPO / "docs" / "research" / "idea-discovery.md").read_text(encoding="utf-8")
    for line in printed.splitlines():
        if line.startswith("| ") and line[2].isdigit():
            assert line in doc, f"docs are out of date: {line}"


def test_results_are_never_overwritten(tmp_path):
    out = tmp_path / "s.json"
    assert main([str(BATCH), "--tries", str(TRIES), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["live_effect"] is False
    with pytest.raises(FileExistsError):
        main([str(BATCH), "--tries", str(TRIES), "--out", str(out)])


def test_the_module_reads_no_prices_and_imports_no_data_layer():
    banned = {"data_loader", "rfa", "requests", "httpx", "urllib", "socket", "subprocess",
              "yfinance", "fredapi", "openai", "google", "sqlite3"}
    for path in (REPO / "reflexive" / "ideas").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
            assert not {n.split(".")[0] for n in names} & banned, path.name
