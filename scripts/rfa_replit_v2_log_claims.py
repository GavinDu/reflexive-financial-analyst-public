"""Check the content of hashed source/runtime witnesses, not their authenticity."""
import json


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate witness field")
        result[key] = value
    return result


def _decode(raw):
    if type(raw) is not bytes:
        return None
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return None


def source_claim_matches(raw, head, tree):
    data = _decode(raw)
    if type(data) is not dict or set(data) != {"before", "after"}:
        return False
    counts = []
    for state in (data["before"], data["after"]):
        if (type(state) is not dict
                or set(state) != {"head", "tree", "clean", "tracked_blobs_verified"}
                or state["head"] != head or state["tree"] != tree
                or state["clean"] is not True
                or type(state["tracked_blobs_verified"]) is not int
                or state["tracked_blobs_verified"] <= 0):
            return False
        counts.append(state["tracked_blobs_verified"])
    return counts[0] == counts[1]


def runtime_claim_matches(raw, pins):
    data = _decode(raw)
    return (type(data) is dict and set(data) == set(pins)
            and all(type(data[key]) is type(value) and data[key] == value
                    for key, value in pins.items()))
