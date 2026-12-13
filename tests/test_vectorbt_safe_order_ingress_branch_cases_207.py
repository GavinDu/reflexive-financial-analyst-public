# Epic #72 port: test cases kept from branch integrate/epic538-vectorbt-record-boundary-207-585.
# They were missing from main and pass against main unchanged.
"""Native receipts reject hostile length overrides and zero-column false-empties."""
import pandas as pd
import pytest

from reflexive.research.vectorbt_order_records import validated_vectorbt_order_records


class HostileLen(pd.DataFrame):
    def __len__(self):
        raise AssertionError("untrusted __len__ executed")


def test_hostile_len_subclass_rejected_before_method_invocation():
    with pytest.raises(ValueError, match="schema invalid"):
        validated_vectorbt_order_records(HostileLen(), n_sessions=3, n_assets=2)


def test_zero_columns_nonzero_rows_rejected():
    with pytest.raises(ValueError, match="schema invalid"):
        validated_vectorbt_order_records(pd.DataFrame(index=[0, 1]), n_sessions=3, n_assets=2)
