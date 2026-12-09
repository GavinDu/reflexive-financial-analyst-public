"""Conservative ordering check for *reported* GitHub Actions job steps.

Only step-name metadata is assessed here. Ordered names never attest actual
execution, package versions, a trustworthy runner, or release authorization.
"""
from __future__ import annotations


def required_steps_in_order(
    raw_steps: list[dict], required_names: tuple[str, ...],
) -> bool:
    """Accept required steps once each in the specified source workflow order.

    Optional completed or skipped steps may appear anywhere. Reject duplicate,
    absent, malformed, or out-of-order reported names without coercing values.
    """
    if (type(raw_steps) is not list or len(raw_steps) > 512
            or type(required_names) is not tuple or len(required_names) > 32):
        return False
    positions: dict[str, int] = {}
    for index, step in enumerate(raw_steps):
        if type(step) is not dict or type(step.get("name")) is not str:
            return False
        name = step["name"].strip().casefold()
        if not name or len(name) > 256 or name in positions:
            return False
        positions[name] = index
    required_positions = [positions.get(name) for name in required_names]
    if any(type(position) is not int for position in required_positions):
        return False
    return all(left < right for left, right in zip(
        required_positions, required_positions[1:],
    ))
