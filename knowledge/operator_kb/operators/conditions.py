"""Declared prerequisites, independent of task naming and retrieval scores."""

from __future__ import annotations

import re

from .model import encoded


def unknown(value):
    return value is None or value == "" or (
        isinstance(value, str) and value.strip().casefold() in {"unknown", "none", "null"}
    ) or (isinstance(value, list) and (not value or any(unknown(item) for item in value)))


def _version(value):
    # Deliberately limited to numeric releases. Dev/prerelease/build strings
    # require an explicit exact value rather than silently dropping suffixes.
    if not isinstance(value, str) or not re.fullmatch(r"v?\d+(?:\.\d+)*", value):
        return None
    parts = tuple(map(int, value.removeprefix("v").split(".")))
    while len(parts) > 1 and parts[-1] == 0:
        parts = parts[:-1]
    return parts


def _one(expected, actual):
    if isinstance(expected, str) and expected in {"any", "general"}:
        return "matched", ""
    if unknown(expected) or unknown(actual):
        return "unknown", "not supplied or unknown"
    if isinstance(expected, dict):
        if set(expected) == {"exact_set"}:
            if not isinstance(actual, list) or not isinstance(expected["exact_set"], list):
                return "unknown", "complete list required"
            left, right = [encoded(v) for v in expected["exact_set"]], [encoded(v) for v in actual]
            ok = len(left) == len(set(left)) == len(right) == len(set(right)) and set(left) == set(right)
            return ("matched", "") if ok else ("mismatch", "complete set differs")
        if not isinstance(actual, dict):
            return "unknown", "structured observation required"
        result = match_conditions(expected, actual)
        return result["status"], "; ".join(result["reasons"])
    if isinstance(expected, str) and expected.startswith(("<", ">", "=", "!")):
        version = _version(actual)
        states = []
        for clause in expected.split(","):
            match = re.fullmatch(r"\s*(>=|<=|==|!=|>|<)\s*(v?\d+(?:\.\d+)*)\s*", clause)
            if version is None or match is None:
                return "unknown", "unsupported version expression or release"
            other = _version(match[2])
            size = max(len(version), len(other))
            a, b = version + (0,) * (size - len(version)), other + (0,) * (size - len(other))
            states.append({">=": a >= b, "<=": a <= b, "==": a == b,
                           "!=": a != b, ">": a > b, "<": a < b}[match[1]])
        return ("matched", "") if all(states) else ("mismatch", "version outside range")
    allowed = expected if isinstance(expected, list) else [expected]
    actual = actual if isinstance(actual, list) else [actual]
    def equal(a, b):
        return a.casefold() == b.casefold() if isinstance(a, str) and isinstance(b, str) else a == b
    ok = bool(actual) and all(any(equal(a, b) for b in allowed) for a in actual)
    return ("matched", "") if ok else ("mismatch", "outside declared alternatives")


def match_conditions(required: dict, observed: dict) -> dict:
    states, reasons = [], []
    for key, expected in required.items():
        state, reason = _one(expected, observed.get(key))
        states.append(state)
        if reason:
            reasons.append(f"{key}: {reason}")
    return {"status": "mismatch" if "mismatch" in states else "unknown" if "unknown" in states else "matched",
            "reasons": reasons}
