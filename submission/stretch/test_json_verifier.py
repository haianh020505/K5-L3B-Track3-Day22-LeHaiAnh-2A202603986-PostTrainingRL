"""Unit tests for Bonus S3 strict JSON `net_quantity` verifier."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 135}', "135"),
        ('{"net_quantity": -24}', "-24"),
        ('{"net_quantity": 0}', "0"),
        ('  {\n  "net_quantity": 42\n}  ', "42"),
        ('{"steps": "120 + 45 - 30 = 135", "net_quantity": 135}', "135"),
    ],
)
def test_valid_json_net_quantity(text, answer):
    assert parse_net_quantity(text) == int(answer)
    assert verify_json_net_quantity(text, answer, truncated=False) == 1.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 0, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
        ('{"meta": {"x": 1, "x": 2}, "net_quantity": 12}', "12"),
    ],
)
def test_rejects_duplicate_keys(text, answer):
    assert parse_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_rejects_boolean_values(text, answer):
    assert parse_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 13}', "12", False),
        ('{"net_quantity": 12.0}', "12", False),
        ('{"net_quantity": "12"}', "12", False),
        ('{"net_quantity": null}', "0", False),
        ('{"net_quantity": [12]}', "12", False),
        ('{"quantity": 12}', "12", False),
        ('[12]', "12", False),
        ('{"net_quantity": 12} extra', "12", False),
        ('{"net_quantity": 12', "12", False),
        ('{"net_quantity": NaN}', "0", False),
        ('{"net_quantity": 12}', "12", True),
        ('{"net_quantity": 12}', "012", False),
    ],
)
def test_rejects_wrong_types_values_and_truncation(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated=truncated) == 0.0
