"""Validate weighted forward-observation support, not independent event count."""
from math import isfinite


def require_density_sample_support(
    *, ess: float, fold: dict, available_h5_rows: int,
) -> None:
    """ESS is computed over the positive-weight raw H5 labels used by KDE.

    Rolling event weights can cover more labels than original events. These
    counts bound the modeled support; they do not attest independent samples.
    """
    conditional = fold.get("conditional_samples")
    baseline = fold.get("baseline_samples")
    if (type(available_h5_rows) is not int
            or type(conditional) is not int or type(baseline) is not int
            or not 30 <= conditional <= baseline <= available_h5_rows
            or baseline < 100
            or type(ess) not in (int, float) or not isfinite(ess)
            or not 1 <= ess <= conditional):
        raise ValueError("OOS scored evidence contains invalid density sample support")
