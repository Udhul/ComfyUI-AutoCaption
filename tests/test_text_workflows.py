"""Preserve typed JSON values and reject ambiguous provider output."""

import json

import pytest

from autocaption.nodes.structured_text import JSONExtract


@pytest.mark.parametrize("pointer,expected", [
    ("/positive", "a cat"),
    ("/negative", ""),
    ("/edits/0", "gold fur"),
    ("/a~1b/~0key", "escaped"),
    ("/", "empty key"),
    ("/enabled", "false"),
    ("/strength", "0.25"),
    ("/nothing", "null"),
    ("/edits", '["gold fur","blue eyes"]'),
])
def test_json_pointer_preserves_typed_values(pointer, expected):
    text = json.dumps({"positive": "a cat", "negative": "", "edits": ["gold fur", "blue eyes"],
                       "a/b": {"~key": "escaped"}, "": "empty key", "enabled": False,
                       "strength": 0.25, "nothing": None})
    assert JSONExtract.execute(text, pointer).result == (expected, True)


@pytest.mark.parametrize("text", [
    'Here is JSON: {"prompt":"cat"}',
    '```json\n{"prompt":"cat"}\n```\nextra text',
    '{"prompt":"cat","prompt":"dog"}',
    '{"prompt":NaN}',
    '{"prompt":Infinity}',
    '{"prompt":1e999}',
    '{"prompt":}',
])
def test_invalid_or_ambiguous_json_never_silently_falls_back(text):
    with pytest.raises(ValueError):
        JSONExtract.execute(text, "/prompt", "default", "fallback")
