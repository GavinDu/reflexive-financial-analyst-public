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
        require_point_in_time=True,
    )
    assert not state.macro.empty
    assert state.data_provenance["price_point_in_time_status"] == (
        "synthetic_local_first_observed"
    )
    assert state.data_provenance["price_source_use_receipts"]
    assert state.close.attrs["source_vintage_records"]
    assert state.close.attrs["decision_asof_index"] is not None
    assert state.data_provenance["macro_availability_policy"] == (
        "synthetic_local_first_observed"
    )
    assert state.data_provenance["macro_point_in_time_attested"] is False
    assert state.data_provenance["macro_source_use_receipts"]
    assert state.macro.attrs["source_use_receipts"]
    assert state.macro.attrs["source_use_receipt_objects"]

    raw_macro = pd.DataFrame(
        {"CPIAUCSL": [300.0] * len(panels["close"])},
        index=panels["close"].index,
    )
    raw_state = build_state_from_frames(
        panels["close"],
        panels["volume"],
        panels["ohlc"],
        raw_macro,
        require_point_in_time=False,
    )
    assert raw_state.macro.empty
    assert raw_state.data_provenance["macro_availability_policy"] == (
        "omitted_missing_source_vintage_receipts"
    )


def test_point_in_time_state_rejects_price_panel_without_vintage_receipts():
    import pytest

    panels = make_synthetic_bars(years=1)
    unvintaged_close = panels["close"].copy()
    unvintaged_close.attrs.clear()
    with pytest.raises(ValueError, match="per-observation price vintages"):
        build_state_from_frames(
            unvintaged_close,
            panels["volume"],
            panels["ohlc"],
            panels["macro"],
            require_point_in_time=True,
        )


def test_state_builder_shallowly_preserves_source_vintage_metadata():
    panels = make_synthetic_bars(years=1)
    source_records = panels["close"].attrs["source_vintage_records"]
    decision_clock = panels["close"].attrs["decision_asof_index"]

    state = build_state_from_frames(
        panels["close"],
        panels["volume"],
        panels["ohlc"],
        panels["macro"],
        require_point_in_time=True,
    )

    # The source receipt collection is treated as read-only input metadata. Calendar
    # alignment must not recursively clone the full receipt graph or mutate
    # the caller's frame while stripping attrs for pandas factor operations.
    assert panels["close"].attrs["source_vintage_records"] is source_records
    assert panels["close"].attrs["decision_asof_index"] is decision_clock
    assert state.close.attrs is not panels["close"].attrs
    assert state.close.attrs["source_vintage_records"] is source_records
    assert state.close.attrs["decision_asof_index"] is decision_clock
