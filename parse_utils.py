"""Helpers for parsing loosely formatted LLM fields."""

import math
import re
from typing import Any


def parse_llm_number(value: Any, default: float = 0.0) -> float:
    """Read a finite number or numeric prefix, falling back on invalid fields."""
    if isinstance(value, str):
        match = re.match(r"[\d.]+", value.strip())
        if not match:
            return default
        value = match.group()
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        return default

    try:
        number = float(value)
    except (ValueError, OverflowError):
        return default

    return number if math.isfinite(number) else default


def parse_llm_boolean(value: Any) -> bool:
    """
    Безопасно преобразует значение в bool.

    Важно: обычный bool("false") возвращает True,
    поэтому строки необходимо обрабатывать отдельно.
    """
    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        return value.strip().lower() in {
            "true",
            "1",
            "yes",
            "да",
        }

    if isinstance(value, (int, float)):
        return value != 0

    return False
