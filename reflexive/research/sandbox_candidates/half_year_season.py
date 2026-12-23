"""Sandbox candidate: hold stocks November to April, cash May to October.

From Bouman and Jacobsen (2002), "The Halloween indicator": buy at the end of
October, sell at the end of April. The calendar is all it uses, so the weight
at a close only asks which month the next weekday falls in. No US market
holiday sits on either switch, so the next weekday is the next session there.
"""

from __future__ import annotations

import pandas as pd


def weights(close: pd.DataFrame) -> pd.DataFrame:
    """Target weights known at each close: 1/n per asset in season, else 0."""
    following = close.index + pd.offsets.BDay(1)
    on = pd.Series(following.month.isin([11, 12, 1, 2, 3, 4]), index=close.index)
    w = pd.DataFrame(1.0 / max(close.shape[1], 1), index=close.index, columns=close.columns)
    return w.where(on, 0.0)
