"""Typed outputs of the belief-game, source-weight and allocation research.

These are contracts only: the shapes that the analysis produces and the next
stage consumes, with the invariants each must keep. Nothing here estimates,
predicts or trades. Inputs (prices, market-implied odds, holdings, source
priors, news, claims and stances) are provider records defined in
``data_loader.providers.schema``; causal edges use
``reflexive.research.causal_claims.CausalEdgeHypothesis``.

The three belief quantities are kept apart, as the public-belief decision
record requires (RFA-PUBLIC-BELIEF-DECISIONS-1):

* ``P``  evidence posterior from official data and resolved claims,
* ``B``  public belief from weighted, origin-capped stances,
* ``Pi`` market-implied probability.

All are stored as log-odds.
"""

from __future__ import annotations

import math
import re
from datetime import UTC, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .model_training import PretrainedModel, models_clean_from

CONTRACT_VERSION = "rfa/belief-contracts/1"

# The smallest number of sessions over which a belief-game fit is reported as
# anything but insufficient data. Offline simulation on planted parameters
# recovered most coefficients reliably only from about 126 sessions.
MIN_GAME_SESSIONS = 126
# Largest tilt from the strategic weight any implication may carry, in
# percentage points, once its signal has passed promotion.
MAX_TILT_PCT = 5.0

_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}$")
_INSTRUMENT = re.compile(r"^[A-Z0-9][A-Z0-9.=^_-]{0,31}$")


def _aware(value, field: str):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError(f"{field} requires an explicit UTC offset")
    return value.astimezone(UTC)


def _id(value: str, field: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase slug")
    return value


def _finite(value, field: str):
    if value is not None and not math.isfinite(value):
        raise ValueError(f"{field} must be finite")
    return value


class _Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BeliefState(_Frozen):
    """P, B and Pi for one hypothesis at one decision cutoff."""

    hypothesis_id: str
    asof: datetime
    p_log_odds: float | None = None
    b_log_odds: float | None = None
    pi_log_odds: float | None = None
    effective_origins: float = Field(ge=0)
    attention: float = Field(ge=0)
    disagreement: float = Field(ge=0, le=1)
    missingness: float = Field(ge=0, le=1)
    price_reporting_excluded: int = Field(default=0, ge=0)
    series_version: str = Field(min_length=1)
    stance_method_version: str = Field(min_length=1)
    # Pretrained models or LLMs that read stances or scored text for this
    # reading. None = not stated, () = none.
    models: tuple[PretrainedModel, ...] | None = Field(default=None, max_length=10)

    _hyp = field_validator("hypothesis_id")(classmethod(lambda c, v: _id(v, "hypothesis_id")))
    _t = field_validator("asof", mode="before")(classmethod(lambda c, v: _aware(v, "asof")))

    @field_validator("p_log_odds", "b_log_odds", "pi_log_odds", "attention",
                     "effective_origins")
    @classmethod
    def _finite_values(cls, value, info):
        return _finite(value, info.field_name)

    @model_validator(mode="after")
    def _some_belief(self):
        if self.p_log_odds is None and self.b_log_odds is None and self.pi_log_odds is None:
            raise ValueError("a belief state needs at least one of P, B or Pi")
        return self

    @property
    def clean_of_model_training(self) -> bool | None:
        """Was this reading taken after every model behind it stopped learning?

        ``None`` when the record does not say which models were used; False when
        a cutoff is unknown.
        """
        if self.models is None:
            return None
        start = models_clean_from(self.models)
        return start is None or self.asof.date() >= start


class LearnedSourceWeight(_Frozen):
    """A source's learned weight: class prior times a shrunk lead multiplier.

    ``weight = prior_weight * (k + n_scored * lead) / (k + n_scored)``, fitted
    only inside ``fold_id`` and held fixed for that fold's test.
    """

    source_id: str
    topic: str | None = None
    fold_id: str = Field(min_length=1, max_length=128)
    prior_weight: float = Field(gt=0, le=1)
    lead: float = Field(ge=0)
    n_scored: int = Field(ge=0)
    k: float = Field(gt=0)
    weight: float = Field(ge=0)
    cap_share: float = Field(default=0.10, gt=0, le=1)
    fitted_through: datetime

    _src = field_validator("source_id")(classmethod(lambda c, v: _id(v, "source_id")))
    _t = field_validator("fitted_through", mode="before")(
        classmethod(lambda c, v: _aware(v, "fitted_through")))

    @field_validator("topic")
    @classmethod
    def _topic(cls, value):
        return None if value is None else _id(value, "topic")

    @field_validator("prior_weight", "lead", "k", "weight")
    @classmethod
    def _finite_values(cls, value, info):
        return _finite(value, info.field_name)

    @model_validator(mode="after")
    def _formula(self):
        expected = self.prior_weight * (self.k + self.n_scored * self.lead) / (
            self.k + self.n_scored
        )
        if not math.isclose(self.weight, expected, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"weight {self.weight} does not match the shrinkage formula ({expected})"
            )
        return self


class Regime(str, Enum):
    CONVERGENT = "convergent"
    HERDING = "herding"
    REFLEXIVE = "reflexive"
    RESOLUTION = "resolution"
    INSUFFICIENT_DATA = "insufficient_data"


class Coefficient(_Frozen):
    estimate: float
    std_error: float = Field(ge=0)

    @field_validator("estimate", "std_error")
    @classmethod
    def _finite_values(cls, value, info):
        return _finite(value, info.field_name)


class BeliefGameEstimate(_Frozen):
    """One fit of the belief game over a window, with its regime label.

    dB = a (P - B) + h dB(-1) + m dPi(-1);
    dPi = lambda_f (P - Pi) + lambda_c (B - Pi) + g dPi(-1).
    """

    scope_id: str  # a hypothesis id or a family of them
    window_start: datetime
    window_end: datetime
    n_sessions: int = Field(ge=0)
    a: Coefficient | None = None
    h: Coefficient | None = None
    m: Coefficient | None = None
    lambda_f: Coefficient | None = None
    lambda_c: Coefficient | None = None
    g: Coefficient | None = None
    spectral_radius: float | None = Field(default=None, ge=0)
    regime: Regime
    data_kind: Literal["real", "synthetic"]
    estimator_version: str = Field(min_length=1)

    _scope = field_validator("scope_id")(classmethod(lambda c, v: _id(v, "scope_id")))

    @field_validator("window_start", "window_end", mode="before")
    @classmethod
    def _times(cls, value, info):
        return _aware(value, info.field_name)

    @model_validator(mode="after")
    def _consistent(self):
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")
        coefs = (self.a, self.h, self.m, self.lambda_f, self.lambda_c, self.g)
        if self.n_sessions < MIN_GAME_SESSIONS:
            if self.regime is not Regime.INSUFFICIENT_DATA:
                raise ValueError(
                    f"fewer than {MIN_GAME_SESSIONS} sessions must be labelled "
                    "insufficient_data"
                )
        elif self.regime is not Regime.INSUFFICIENT_DATA and (
            any(c is None for c in coefs) or self.spectral_radius is None
        ):
            raise ValueError("a regime label needs every coefficient and the spectral radius")
        if self.regime is Regime.REFLEXIVE and (self.spectral_radius or 0) < 0.95:
            raise ValueError("a reflexive regime needs a spectral radius of at least 0.95")
        return self


class AllocationImplication(_Frozen):
    """What one hypothesis would mean for one instrument. Analysis only.

    The tilt is zero until the hypothesis's signal has passed the promotion
    gate; after that it is capped. A regime can add a stress scenario without
    any tilt.
    """

    hypothesis_id: str
    instrument_id: str
    asof: datetime
    sign_if_true: Literal[-1, 1]
    p: float | None = Field(default=None, ge=0, le=1)
    pi: float | None = Field(default=None, ge=0, le=1)
    regime: Regime
    promoted: bool = False
    kappa: float = Field(default=0.0, ge=0, le=1)
    tilt_pct: float = 0.0
    adds_stress_scenario: bool = False
    status: Literal["analysis_only"] = "analysis_only"
    broker_execution_allowed: Literal[False] = False

    _hyp = field_validator("hypothesis_id")(classmethod(lambda c, v: _id(v, "hypothesis_id")))
    _t = field_validator("asof", mode="before")(classmethod(lambda c, v: _aware(v, "asof")))

    @field_validator("instrument_id")
    @classmethod
    def _symbol(cls, value):
        if not isinstance(value, str) or not _INSTRUMENT.fullmatch(value):
            raise ValueError("instrument_id must be an upper-case instrument symbol")
        return value

    @field_validator("p", "pi", "kappa", "tilt_pct")
    @classmethod
    def _finite_values(cls, value, info):
        return _finite(value, info.field_name)

    @model_validator(mode="after")
    def _gated(self):
        if not self.promoted and (self.kappa != 0 or self.tilt_pct != 0):
            raise ValueError("an unpromoted hypothesis carries no tilt")
        if abs(self.tilt_pct) > MAX_TILT_PCT:
            raise ValueError(f"tilt is capped at {MAX_TILT_PCT} percentage points")
        if self.tilt_pct != 0:
            if self.p is None or self.pi is None:
                raise ValueError("a tilt needs both P and Pi")
            direction = self.sign_if_true * (self.p - self.pi)
            if direction == 0 or math.copysign(1, direction) != math.copysign(1, self.tilt_pct):
                raise ValueError("the tilt must follow the sign of the P minus Pi gap")
        return self


__all__ = [
    "CONTRACT_VERSION",
    "MAX_TILT_PCT",
    "MIN_GAME_SESSIONS",
    "AllocationImplication",
    "BeliefGameEstimate",
    "BeliefState",
    "Coefficient",
    "LearnedSourceWeight",
    "Regime",
]
