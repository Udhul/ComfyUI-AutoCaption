"""Composable prompt lists and JSON extraction through actual ComfyUI execution."""

import json

import pytest

from comfy_execution.graph_utils import ExecutionBlocker
from autocaption.nodes.text_utils import TextAdder, TextReplacer
from autocaption.nodes.structured_text import JSONExtract, TextList


def test_adder_broadcasts_caption_and_instruction_lists():
    result = TextAdder.execute(["Keep the composition."], ["Cat: ", "Dog: "], [" Improve lighting.", " Add snow."])
    assert result.result == (["Cat: Keep the composition. Improve lighting.",
                              "Dog: Keep the composition. Add snow."],)


def test_adder_repeats_last_of_every_shorter_input():
    assert TextAdder.execute(["a", "b", "c"], ["1:", "2:"], ["!"]).result == (["1:a!", "2:b!", "2:c!"],)


def test_replacer_broadcasts_patterns_and_replacements():
    assert TextReplacer.execute(["red cat", "blue dog"], ["red", "blue"], ["gold", "silver"]).result == (["gold cat", "silver dog"],)
    assert TextReplacer.execute(["red cat"], ["red"], ["gold", "silver"]).result == (["gold cat", "silver cat"],)


@pytest.mark.parametrize("node,args", [
    (TextAdder, ([], ["prefix"], ["postfix"])),
    (TextAdder, (["text"], [], [""])),
    (TextReplacer, ([], ["find"], ["replace"])),
])
def test_empty_transform_inputs_block_downstream(node, args):
    output = node.execute(*args).result[0]
    assert len(output) == 1 and isinstance(output[0], ExecutionBlocker)
    assert output[0].message is None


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


def test_json_root_fence_and_unicode():
    assert JSONExtract.execute('```json\n{"prompt":"고양이"}\n```').result == ("고양이", True)
    assert JSONExtract.execute('```\n["a", "b"]\n```', "").result == ('["a","b"]', True)


@pytest.mark.parametrize("pointer", ["/missing", "/items/9", "/items/-", "/items/01", "/scalar/deeper", "/items/" + "9" * 5000])
def test_missing_paths_require_explicit_fallback(pointer):
    text = '{"items":["one"],"scalar":42}'
    with pytest.raises(ValueError, match="did not match"):
        JSONExtract.execute(text, pointer)
    assert JSONExtract.execute(text, pointer, "default", "fallback").result == ("fallback", False)


@pytest.mark.parametrize("pointer", ["positive", "#/positive", "/bad~2escape", "/trailing~"])
def test_invalid_pointer_syntax_is_not_a_missing_value(pointer):
    with pytest.raises(ValueError, match="JSON Pointer"):
        JSONExtract.execute('{"positive":"cat"}', pointer, "default", "fallback")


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


def test_text_list_sources_preserve_prompt_boundaries():
    assert TextList.execute(" first \r\n\r\nsecond ").result == (["first", "second"],)
    assert TextList.execute("First line\nsecond line\n\nNext prompt", "paragraphs").result == (["First line\nsecond line", "Next prompt"],)
    assert TextList.execute('[" spaced ", "", "multi\\nline"]', "json", False).result == ([" spaced ", "", "multi\nline"],)


@pytest.mark.parametrize("text", ['[1,"caption"]', '{"prompt":"caption"}', '[["caption"]]'])
def test_text_list_json_rejects_non_string_arrays(text):
    with pytest.raises(ValueError, match="array of strings"):
        TextList.execute(text, "json")


async def test_text_list_scheduler_emits_blocker_instead_of_empty_encoder_input():
    import execution
    import nodes

    parsed = await execution._async_map_node_over_list("test", "list", TextList,
        {"text": ["  \n"], "format": ["lines"], "skip_empty": [True]}, TextList.FUNCTION)
    values, _, _ = execution.get_output_from_returns(parsed, TextList)

    class NoInferenceClip:
        def tokenize(self, text):
            pytest.fail("Blocked prompt must never call an encoder.")

    encoded = await execution._async_map_node_over_list("test", "encode", nodes.CLIPTextEncode(),
        {"text": values[0], "clip": [NoInferenceClip()]}, "encode")
    assert len(encoded) == 1 and isinstance(encoded[0], ExecutionBlocker)
    assert encoded[0].message is None


async def test_json_values_map_over_prompt_batch_with_real_comfy_scheduler():
    import execution

    outputs = await execution._async_map_node_over_list("test", "extract", JSONExtract,
        {"text": ['{"positive":"cat"}', '{"positive":"dog"}'], "pointer": ["/positive"],
         "on_missing": ["error"], "default_value": [""]}, JSONExtract.FUNCTION)
    values, _, _ = execution.get_output_from_returns(outputs, JSONExtract)
    assert values == [["cat", "dog"], [True, True]]


def test_text_list_keeps_empty_strings_when_requested():
    assert TextList.execute("", "lines", False).result == ([""],)
    assert TextList.execute("first\n", "lines", False).result == (["first", ""],)


def test_text_list_broadcasts_source_format_and_skip_controls():
    result = TextList.execute(["a\nb", '["c","d"]'], ["lines", "json"], [True])
    assert result.result == (["a", "b", "c", "d"],)
    assert TextList.execute(["", "cat"], "lines", True).result == (["cat"],)
    assert TextList.execute(["[]", '["cat"]'], "json", True).result == (["cat"],)


async def test_empty_text_sources_do_not_block_valid_generation_siblings(monkeypatch):
    import execution
    from autocaption.core import model as resources
    from autocaption.core.model import ModelHandle
    from autocaption.core.providers import Generation, ModelConfig
    from autocaption.nodes.inference import Inference

    requests = []

    class NoInferenceProvider:
        def __init__(self, config):
            self.last_model_id = ""

        async def generate(self, model_id, prompt, system, images, parameters):
            requests.append(prompt)
            return Generation("fixture:" + prompt)

    monkeypatch.setattr(resources, "Provider", NoInferenceProvider)
    parsed = await execution._async_map_node_over_list("test", "list", TextList,
        {"text": ["", "cat"], "format": ["lines"], "skip_empty": [True]}, TextList.FUNCTION)
    sources, _, _ = execution.get_output_from_returns(parsed, TextList)
    assert sources == [["cat"]]
    generated = await execution._async_map_node_over_list("test", "generate", Inference,
        {"prompt": sources[0], "model_proxy": [ModelHandle(ModelConfig("openai_compatible", model="fixture"))]},
        Inference.FUNCTION)
    generated = await execution.resolve_map_node_over_list_results(generated)
    results, _, _ = execution.get_output_from_returns(generated, Inference)
    assert requests == ["cat"]
    assert results[0] == ["fixture:cat"]
