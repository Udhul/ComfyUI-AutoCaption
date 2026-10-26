"""Strict JSON shared by node settings and structured text outputs."""

import json
import math


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("JSON objects must not contain duplicate keys.")
        result[key] = value
    return result


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("JSON numbers must be finite.")
    return number


def parse_json(text):
    """Reject ambiguous/nonfinite input without echoing its contents in errors."""
    if not isinstance(text, str):
        raise ValueError("JSON input must be text.")
    try:
        return json.loads(text, object_pairs_hook=_object, parse_float=_number,
                          parse_constant=_number)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}.") from None
    except RecursionError:
        raise ValueError("JSON input is nested too deeply.") from None
