"""Fill a missing baseline or main book from one strategy's own positions.

Both need the strategy's ``SkillPanel``: its instruments, positions and the
returns they earned. The positions themselves and the plain input are never
filled in, so the checks that need them stay "not run"
(docs/research/stand-ins.md).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from ..research.skill_contracts import SkillPanel, SkillPolicy
from ..research.stand_in_contracts import StandIn, StandIns
from ..research.stand_ins import baseline_exposure, equal_weight, synthetic_holdings
from .contracts import ProductionStrategy, StrategyReturns, StrategySpec

BOOK_ID = "synthetic-main-book"


def unlisted_instruments(spec: StrategySpec, panel: SkillPanel) -> list[str]:
    """Universe names the positions leave out ("AAPL@open" counts as AAPL).

    An equal weight of only the names a strategy chose is not its market.
    """
    return sorted(set(spec.universe) - {i.partition("@")[0] for i in panel.instruments})


def _frames(panel: SkillPanel) -> tuple[pd.DataFrame, pd.DataFrame]:
    index, columns = pd.DatetimeIndex(panel.dates), list(panel.instruments)
    return (pd.DataFrame(np.array(panel.positions, dtype=float), index, columns),
            pd.DataFrame(np.array(panel.asset_returns, dtype=float), index, columns))


def adds_up(returns: StrategyReturns, panel: SkillPanel) -> bool:
    """Whether the positions cover every day of the returns and earn them.

    A panel that covers fewer days would shorten the evidence to the days it has.
    """
    earned = dict(zip(panel.dates, (np.array(panel.positions, dtype=float)
                                    * np.array(panel.asset_returns, dtype=float)).sum(axis=1),
                      strict=True))
    tolerance = SkillPolicy().tolerance
    return all(d in earned and abs(earned[d] - g) <= tolerance
               for d, g in zip(returns.dates, returns.gross, strict=True))


def _series(like: StrategyReturns, *, strategy_id: str, role: str, held: pd.DataFrame,
            rets: pd.DataFrame, engine: str, **kw) -> StrategyReturns:
    traded = held.diff().abs().sum(axis=1)  # the first day starts out holding
    return StrategyReturns(
        strategy_id=strategy_id, role=role,
        dates=tuple(held.index.strftime("%Y-%m-%d")),
        gross=tuple(map(float, (held * rets).sum(axis=1))),
        turnover=tuple(map(float, traded)),
        cost_bps=like.cost_bps, engine=engine,
        engine_config_sha256=hashlib.sha256(
            json.dumps([engine, strategy_id]).encode()).hexdigest(), **kw)


def baseline_from_positions(
    returns: StrategyReturns, panel: SkillPanel, setting: StandIns
) -> StrategyReturns:
    """Equal weight in the same instruments at the strategy's average net position.

    Cash when it is market neutral. The same rule as the paper evaluators' B1.
    """
    if not adds_up(returns, panel):
        raise ValueError(f"no baseline for {returns.strategy_id}: its positions do not cover "
                         "every day or do not add up to its returns")
    held, rets = _frames(panel)
    days = held.index.isin(pd.DatetimeIndex(returns.dates))
    return _series(
        returns, strategy_id="baseline-from-positions", role="baseline",
        held=equal_weight(rets, baseline_exposure(held.loc[days])), rets=rets,
        engine=setting.version, evidence_kind=returns.evidence_kind,
        data_panel_sha256=returns.data_panel_sha256, lineage_sha256=returns.lineage_sha256)


def synthetic_book(
    returns: StrategyReturns, panel: SkillPanel, setting: StandIns, *, now: str
) -> ProductionStrategy:
    """The synthetic holdings, held in the strategy's own instruments."""
    _, rets = _frames(panel)
    series = _series(
        returns, strategy_id=BOOK_ID, role="production",
        held=synthetic_holdings(rets.index, list(rets.columns), seed=setting.seed), rets=rets,
        engine=f"{setting.version} seed {setting.seed}")
    return ProductionStrategy(
        strategy_id=BOOK_ID, version=setting.version,
        description="Made-up long-only main book; stands in for one that was not supplied.",
        code_sha256=series.engine_config_sha256, config_sha256=series.engine_config_sha256,
        book_weight=1.0, approved_at=now, returns=series, synthetic=True)


def baseline_note(baseline: StrategyReturns) -> StandIn:
    return StandIn(
        fills="baseline", kind="derived", returns_sha256=baseline.sha256(),
        text=("No comparison series was supplied. Equal weight in the strategy's own "
              "instruments at its average net position was used (cash if market neutral)."))


def book_note(production: Sequence[ProductionStrategy]) -> StandIn:
    digests: Mapping[str, str] = {p.strategy_id: p.returns.sha256() for p in production}
    return StandIn(
        fills="main_book", kind="synthetic",
        returns_sha256=hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest(),
        text=("The main book is made up. It decided nothing, and what this strategy adds to "
              "your real book is not known."))


__all__ = ["adds_up", "baseline_from_positions", "baseline_note", "book_note", "synthetic_book",
           "unlisted_instruments"]
