"""Which assets an instrument profile lets the pipeline move; shared by rfa-allocate and rfa-constrain."""

from datetime import UTC, datetime

from pydantic import ValidationError

from data_loader.providers.schema import Eligibility, InstrumentProfile


def research_only(
    instruments: object, assets: list, asof: object = None
) -> list[int] | str:
    """Positions of the assets that are research-only, or a reason code.

    Without profiles nothing changes. With them, every asset but CASH needs a valid profile
    for itself; a missing or malformed one stops the proposal instead of being guessed.
    """
    if instruments is None:
        return []
    if type(instruments) is not dict:
        return "invalid_instrument_profiles"

    when = None
    if asof is not None:
        if type(asof) is not str:
            return "invalid_instrument_profiles"
        try:
            when = datetime.fromisoformat(asof)
        except ValueError:
            return "invalid_instrument_profiles"
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)

    frozen = []
    for i, asset in enumerate(assets):
        if asset == "CASH":
            continue
        raw = instruments.get(asset)
        if raw is None:
            return "missing_instrument_profile"
        try:
            profile = InstrumentProfile.model_validate(raw)
        except ValidationError:
            return "invalid_instrument_profiles"
        if profile.instrument_id != asset:
            return "invalid_instrument_profiles"
        if when is not None and profile.valid_from > when:
            return "instrument_profile_not_in_force_yet"
        if profile.eligibility is Eligibility.RESEARCH:
            frozen.append(i)
    return frozen
