"""Validate configuration before side effects and reuse image preparation safely."""

import json

import pytest
import torch

from autocaption.core import model as resources
from autocaption.core.images import image_batches, image_data_url
from autocaption.core.model import ModelHandle
from autocaption.core.providers import Generation, ModelConfig
from autocaption.nodes import inference
from autocaption.nodes.inference import Inference
from autocaption.nodes.model import ModelLoader, UnloadModel
from autocaption.nodes.parameters import GenerationSettings
from autocaption.nodes.text_utils import TextJoiner


@pytest.fixture
def provider(monkeypatch):
    events = []

    class FixtureProvider:
        def __init__(self, config):
            events.append("connect")
            self.last_model_id = ""

        async def generate(self, model_id, prompt, system, images, parameters):
            events.append((prompt, list(images), parameters))
            return Generation("fixture:" + prompt)

    monkeypatch.setattr(resources, "Provider", FixtureProvider)
    return events


def connection():
    return ModelHandle(ModelConfig("openai_compatible", model="fixture"))


@pytest.mark.parametrize("values", [
    {"temperature": float("nan")}, {"temperature": -2}, {"temperature": True},
    {"seed": float("nan")}, {"seed": -2}, {"seed": 1.5},
    {"top_p": float("nan")}, {"top_k": -2},
    {"max_tokens": float("inf")}, {"thinking_budget": -1},
])
def test_settings_reject_invalid_controls_instead_of_omitting_them(values):
    with pytest.raises(ValueError):
        GenerationSettings.execute(**values)


@pytest.mark.parametrize("values", [
    {"temperature": float("nan")}, {"seed": -2},
    {"parameters": '{"temperature":0.1,"temperature":0.9}'},
    {"prompt_template": ["{prompt}", 7]}, {"system_prompt": {}},
    {"fallback_text": False}, {"release_comfy_models": "false"},
])
async def test_generation_config_errors_precede_provider_or_memory_operations(provider, values):
    with pytest.raises(ValueError):
        await Inference.execute(connection(), "caption", **values)
    assert provider == []


@pytest.mark.parametrize("field", ["advanced", "json_schema"])
def test_settings_reject_duplicate_keys_in_nested_json(field):
    with pytest.raises(ValueError, match="duplicate"):
        GenerationSettings.execute(**{field: '{"properties":{"prompt":{},"prompt":{}}}'})


def test_loader_rejects_ambiguous_or_nonfinite_load_settings():
    for options in ['{"context_length":2048,"context_length":4096}', '{"context_length":NaN}']:
        with pytest.raises(ValueError):
            ModelLoader.execute("lmstudio", "", "model", lifecycle="managed", load_options=options)


async def test_manual_unload_rejects_multiple_connections_before_accessing_server(provider):
    with pytest.raises(ValueError, match="exactly one"):
        await UnloadModel.execute([connection(), connection()], ["caption"])
    assert provider == []


def test_joiner_does_not_silently_discard_multiple_separators():
    with pytest.raises(ValueError, match="one separator"):
        TextJoiner.execute(["cat", "dog"], [",", "\n"])


def test_image_contract_errors_are_actionable_before_provider_work():
    import numpy as np

    with pytest.raises(ValueError, match="ComfyUI"):
        image_batches(np.zeros((1, 4, 5, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="floating-point"):
        image_data_url(torch.zeros((4, 5, 3), dtype=torch.uint8))


async def test_prompt_variations_encode_the_repeated_reference_group_only_once(provider, monkeypatch):
    calls = []

    def encode(image):
        calls.append(tuple(image.shape))
        return "data:image/png;base64,fixture"

    monkeypatch.setattr(inference, "image_data_url", encode)
    output = await Inference.execute(connection(), ["one", "two", "three"],
                                    image=torch.zeros(2, 4, 5, 3), inference_mode="per_batch")
    assert len(output.result[0]) == 3
    assert calls == [(4, 5, 3), (4, 5, 3)]
    assert [len(event[1]) for event in provider[1:]] == [2, 2, 2]


async def test_image_preparation_failure_does_not_reuse_a_partial_group(provider, monkeypatch):
    calls = 0

    def encode(image):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("fixture image failure")
        return f"data:image/png;base64,fixture{calls}"

    monkeypatch.setattr(inference, "image_data_url", encode)
    output = await Inference.execute(connection(), ["one", "two"], image=torch.zeros(2, 4, 5, 3),
                                    inference_mode="per_batch", on_error="continue")
    assert calls == 4
    assert [json.loads(status)["ok"] for status in output.result[2]] == [False, True]
    assert provider[1][1] == ["data:image/png;base64,fixture3", "data:image/png;base64,fixture4"]
