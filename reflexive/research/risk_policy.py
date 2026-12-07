"""Versioned, bounded research risk-policy configuration.

Configuration hashes are reproducible; approval and external custody are not
inferred from a hash. No policy document grants broker execution.
"""

from __future__ import annotations

import json
from hashlib import sha256

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RiskPolicyV1(BaseModel):
    # A safety policy cannot silently interpret "1.0", True or Infinity as
    # a trusted limit. Source custody and signed deployment are separate.
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False
    )
    schema_version: str = "rfa/risk-policy/1"
    policy_owner: str = Field(min_length=1)
    max_quote_age_seconds: int = Field(ge=0, le=86400)
    max_gross_leverage: float = Field(ge=0, le=2)
    max_position_concentration: float = Field(ge=0, le=1)
    max_scenario_cvar_loss: float = Field(ge=0, le=1)
    max_order_participation: float = Field(ge=0, le=1)
    max_turnover: float = Field(ge=0, le=2)
    min_cash: float = Field(ge=0)
    broker_execution_enabled: bool = False

    @model_validator(mode="after")
    def fail_closed(self):
        if self.schema_version != "rfa/risk-policy/1":
            raise ValueError("unsupported policy schema")
        if not self.policy_owner.strip():
            raise ValueError("policy owner must be nonblank")
        if self.broker_execution_enabled:
            raise ValueError("broker execution is disabled by architecture")
        return self

    def fingerprint(self) -> str:
        data = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        return sha256(data).hexdigest()
