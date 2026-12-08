"""Bonus S3: Strict JSON verifier for `net_quantity` outputs.

Rejects duplicate keys (at any nesting depth), boolean values (`true`/`false`),
floats/strings/null, non-standard JSON constants (NaN/Infinity), malformed JSON,
and truncated completions. Uses Python standard library only.
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"^(?:0|-?[1-9][0-9]*)\Z", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_nonstandard_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant: {token!r}")


def parse_net_quantity(text: str) -> int | None:
    """Parse a JSON object containing a strict integer `net_quantity` field."""
    if not isinstance(text, str):
        return None
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_constant,
        )
    except (ValueError, TypeError):
        return None

    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return None

    value = parsed["net_quantity"]
    # Reject bool explicitly because bool is a subclass of int in Python.
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Score a JSON completion against canonical C0 integer `answer`."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or not _CANONICAL_INT_RE.match(answer):
        return 0.0
    value = parse_net_quantity(text)
    if value is None:
        return 0.0
    return 1.0 if str(value) == answer else 0.0
