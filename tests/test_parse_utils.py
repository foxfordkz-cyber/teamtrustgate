import pytest

from parse_utils import parse_llm_number


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (8, 8.0),
        (0.75, 0.75),
        ("  9/10 (critical) ", 9.0),
        ("0.85 — высокая уверенность", 0.85),
        (".5", 0.5),
        ("0 points", 0.0),
    ],
)
def test_reads_leading_number_without_using_the_default(value, expected):
    assert parse_llm_number(value, default=5.0) == expected


@pytest.mark.parametrize(
    "value",
    [None, "", "unknown", "about 7", ".", "0.8.5", True, float("inf"), float("nan")],
)
def test_invalid_fields_use_the_callers_default(value):
    assert parse_llm_number(value, default=0.5) == 0.5
