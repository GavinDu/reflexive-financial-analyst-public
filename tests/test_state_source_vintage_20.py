from __future__ import annotations

import pandas as pd

from reflexive.core.state import build_state_from_frames, make_synthetic_bars


def test_state_builder_uses_synthetic_vintages_and_drops_unvintaged_macro():
    panels = make_synthetic_bars(years=1)
    state = build_state_from_frames(
        panels["close"],
        panels["volume"],
        panels["ohlc"],
        panels["macro"],
    )
    assert not state.macro.empty
    assert state.data_provenance["macro_availability_policy"] == (
        "synthetic_local_first_observed"
    )
    assert state.data_provenance["macro_point_in_time_attested"] is False
    assert state.data_provenance["macro_source_use_receipts"]

    raw_macro = pd.DataFrame(
        {"CPIAUCSL": [300.0] * len(panels["close"])},
        index=panels["close"].index,
    )
    raw_state = build_state_from_frames(
        panels["close"],
        panels["volume"],
        panels["ohlc"],
        raw_macro,
    )
    assert raw_state.macro.empty
    assert raw_state.data_provenance["macro_availability_policy"] == (
        "omitted_missing_source_vintage_receipts"
    )
