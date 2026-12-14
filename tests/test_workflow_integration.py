"""Real Comfy scheduling and encoder handoffs, with protocol spies and no inference.

The CLIP/VAE fixtures only record arguments and return tiny marker tensors.
They do not claim that model quality, numerical conditioning, or GPU kernels were tested.
"""

import base64
from io import BytesIO
import json

import pytest
import torch
from PIL import Image

import nodes as comfy_nodes
from comfy_api.latest import _io, io
from comfy_execution.graph_utils import ExecutionBlocker
from comfy_extras.nodes_qwen import TextEncodeQwenImageEditPlus, TextEncodeQwenImage21
from comfy_extras.nodes_string import StringFormat
from comfy_extras.nodes_textgen import TextGenerate
from execution import _async_map_node_over_list, get_output_from_returns, resolve_map_node_over_list_results

from autocaption.core import model as resources
from autocaption.core.model import ModelHandle
from autocaption.core.providers import Generation, ModelConfig
from autocaption.nodes.dataset import LoadDataset
from autocaption.nodes.structured_text import TextList
from autocaption.nodes.utils import BatchCreator, BatchCreatorLarge, BatchCreatorExpanding, ListItemSelector, MatchingIndices
from autocaption.nodes.encoders import ShardedTextEncoderLoader
from autocaption.nodes.inference import Generate, Inference


async def schedule(node_type, **inputs):
    """Use ComfyUI's actual list mapper, V3 input expansion, and output merging."""
    if issubclass(node_type, io.ComfyNode):
        instance = node_type
        live_inputs = {key: values[0] if values else None for key, values in inputs.items()}
        _, _, v3_data = _io.get_finalized_class_inputs(node_type.INPUT_TYPES(), live_inputs)
        v3_data["hidden_inputs"] = {}
    else:
        instance, v3_data = node_type(), None
    returns = await _async_map_node_over_list(
        "autocaption-test", node_type.__name__, instance, inputs, instance.FUNCTION, v3_data=v3_data,
    )
    returns = await resolve_map_node_over_list_results(returns)
    output, _, expanded = get_output_from_returns(returns, instance)
    assert not expanded
    return output


class EncoderSpy:
    """Record the native encoder contract without loading or running a model."""

    def __init__(self):
        self.calls = []

    def tokenize(self, text, **kwargs):
        tokens = {"text": text, "options": kwargs}
        self.calls.append(tokens)
        return tokens

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 2, 3), {"fixture_prompt": tokens["text"]}]]


class VAESpy:
    """Record reference-image routing; zeros are fixtures, not encoded pixels."""

    def __init__(self):
        self.calls = []

    def encode(self, image):
        self.calls.append(image)
        return torch.zeros(image.shape[0], 4, 2, 2)


@pytest.fixture
def provider(monkeypatch):
    class ProviderSpy:
        calls = []

        def __init__(self, config):
            self.config = config
            self.last_model_id = ""

        async def load(self):
            self.calls.append({"action": "load"})
            self.last_model_id = "fixture-instance"
            return self.last_model_id

        async def generate(self, model_id, prompt, system_prompt, images, parameters):
            self.calls.append({"action": "generate", "prompt": prompt, "system": system_prompt,
                               "images": images, "parameters": parameters})
            return Generation("caption:" + prompt, model_id="fixture-instance")

    monkeypatch.setattr(resources, "Provider", ProviderSpy)
    return ProviderSpy


def connection():
    return ModelHandle(ModelConfig("lmstudio", model="fixture-model", lifecycle="managed"))


def image_markers(urls):
    """Decode transmitted PNGs independently of the package's image helpers."""
    markers = []
    for url in urls:
        assert url.startswith("data:image/png;base64,")
        with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))) as image:
            markers.append((image.size, image.getpixel((0, 0))))
    return markers


@pytest.mark.parametrize("mode,expected_prompts,expected_images", [
    ("per_input", ["compare first", "compare second", "compare second", "compare second"], [[20], [40], [60], [60]]),
    ("per_batch", ["compare first", "compare second", "compare second", "compare second"], [[20, 40], [60], [60], [60]]),
    ("grouped", ["compare first\n\ncompare second"], [[20, 40, 60]]),
])
async def test_image_modes_preserve_order_and_repeat_last_controls(provider, mode, expected_prompts, expected_images):
    grouped = mode == "grouped"
    outputs = await schedule(
        Inference, model_proxy=[connection()], prompt=["compare first", "compare second"],
        image=[torch.stack([torch.full((5, 7, 3), value / 255) for value in (20, 40)]),
               torch.full((1, 5, 7, 3), 60 / 255)],
        inference_mode=[mode], system_prompt=["system A"] if grouped else ["system A", "system B"],
        parameters=['{"max_tokens": 32}'] if grouped else
                   ['{"max_tokens": 32}', '{"max_tokens": 64}', '{"max_tokens": 96}', '{"max_tokens": 128}'],
    )
    requests = [call for call in provider.calls if call["action"] == "generate"]
    assert [call["prompt"] for call in requests] == expected_prompts
    assert outputs[0] == ["caption:" + prompt for prompt in expected_prompts]
    assert [image_markers(call["images"]) for call in requests] == [
        [((7, 5), (value, value, value)) for value in group] for group in expected_images
    ]
    assert [call["system"] for call in requests] == (["system A"] if grouped else ["system A", "system B", "system B", "system B"])
    assert [call["parameters"]["max_tokens"] for call in requests] == ([32] if grouped else [32, 64, 96, 128])
    assert [(status["index"], status["ok"]) for status in map(json.loads, outputs[2])] == list(enumerate([True] * len(expected_prompts)))


async def assert_encoder_skipped(text):
    clip = EncoderSpy()
    encoded = await schedule(comfy_nodes.CLIPTextEncode, clip=[clip], text=text)
    assert not clip.calls
    assert len(encoded[0]) == 1 and isinstance(encoded[0][0], ExecutionBlocker)
    assert encoded[0][0].message is None


@pytest.mark.parametrize("node,inputs", [
    (BatchCreator, {"input_1": []}),
    (BatchCreatorLarge, {"input_1": []}),
    (BatchCreatorExpanding, {"inputs.input0": []}),
    (TextList, {"text": [" "], "format": ["lines"], "skip_empty": [True]}),
])
async def test_empty_source_skips_native_encoder(node, inputs):
    values = await schedule(node, **inputs)
    await assert_encoder_skipped(values[0])


async def test_no_matching_indices_block_selection_and_native_encoding():
    indices = await schedule(MatchingIndices, matches=[False, False])
    captions = await schedule(ListItemSelector, input_data=["first", "second"], index=indices[0])
    await assert_encoder_skipped(captions[0])


async def test_empty_dataset_branch_silently_skips_generation_and_native_encoder(provider, tmp_path, monkeypatch):
    monkeypatch.setattr("autocaption.nodes.dataset.folder_paths.get_input_directory", lambda: str(tmp_path))
    loaded = await schedule(LoadDataset, folder=[""], recursive=[False], caption_format=["txt"],
                            skip_captioned=[False], batch_size=[8], batch_index=[0])
    captions = await schedule(Generate, model_proxy=[connection()], prompt=["caption this"], image=loaded[0])
    await assert_encoder_skipped(captions[0])
    assert provider.calls == []


async def test_qwen_image21_reference_images_and_positive_negative_prompts_stay_paired():
    clip, vae = EncoderSpy(), VAESpy()
    encoded = await schedule(TextEncodeQwenImage21, **{
        "clip": [clip], "prompt": ["make the coat red"], "negative_prompt": ["blur"],
        "vae": [vae], "resolution": [64],
        "images.image_1": [torch.full((1, 64, 64, 3), 0.25)],
        "images.image_2": [torch.full((1, 64, 64, 3), 0.75)],
    })
    assert [call["text"] for call in clip.calls] == ["make the coat red", "blur"]
    assert all(len(call["options"]["images"]) == 2 for call in clip.calls)
    assert all(call["options"]["keep_vision"] is False for call in clip.calls)
    assert [float(image.mean()) for image in vae.calls] == [0.25, 0.75]
    assert len(encoded[0][0][0][1]["reference_latents"]) == 2
    assert len(encoded[1][0][0][1]["reference_latents"]) == 2
    assert encoded[2][0]["samples"].shape == (1, 64, 4, 4)


async def test_shared_native_clip_routes_generated_text_back_to_same_encoder(monkeypatch):
    """Exercise the real loader/node protocols without loading weights or generating tokens."""
    class GeneratingEncoderSpy(EncoderSpy):
        def __init__(self):
            super().__init__()
            self.generations = []

        def generate(self, tokens, **kwargs):
            self.generations.append((tokens, kwargs))
            return [len(self.generations)]

        def decode(self, token_ids):
            tokens, _ = self.generations[token_ids[0] - 1]
            return "<think>fixture reasoning</think>refined:" + tokens["text"]

    clip = GeneratingEncoderSpy()
    loads = []

    def load_fixture(index, encoder_type, device):
        loads.append((index, encoder_type, device))
        return clip

    monkeypatch.setattr("autocaption.nodes.encoders.load_sharded_encoder", load_fixture)
    loaded = await schedule(ShardedTextEncoderLoader, index=["qwen3/model.safetensors.index.json"],
                            encoder_type=["lumina2"], device=["cpu"])
    generated = await schedule(TextGenerate, clip=loaded[0], prompt=["first scene", "second scene"],
                               max_length=[96], sampling_mode=["off"], thinking=[False],
                               use_default_template=[True], mtp=["off"],
                               system_prompt=["Return descriptive prompt text."])
    encoded = await schedule(comfy_nodes.CLIPTextEncode, clip=loaded[0], text=generated[0])
    assert loads == [("qwen3/model.safetensors.index.json", "lumina2", "cpu")]
    assert loaded[0] == [clip]
    assert generated[:2] == [["refined:first scene", "refined:second scene"],
                         ["fixture reasoning", "fixture reasoning"]]
    assert [entry[0][1]["fixture_prompt"] for entry in encoded[0]] == generated[0]
    assert [call["text"] for call in clip.calls] == [
        "first scene", "second scene", "refined:first scene", "refined:second scene",
    ]
    for tokens, parameters in clip.generations:
        assert tokens["options"]["system_prompt"] == "Return descriptive prompt text."
        assert tokens["options"]["skip_template"] is False
        assert parameters["max_length"] == 96
        assert parameters["do_sample"] is False and parameters["mtp"] is False


@pytest.mark.parametrize("filename", [
    "prompt_refinement_to_image.api.json", "image_edit_refinement.api.json",
    "reference_groups.api.json", "qwen_edit_conditioning.api.json",
    "native_shared_encoder.api.json", "dataset_successful.api.json",
])
async def test_advanced_examples_validate_against_real_node_schemas(filename, package, monkeypatch, tmp_path):
    """Validate graph wiring with a fixture filename catalog, never model loading."""
    from pathlib import Path
    import folder_paths
    from comfy_extras.nodes_post_processing import BatchImagesNode
    from comfy_extras.nodes_primitive import StringMultiline
    from execution import validate_inputs, validate_prompt

    for name in ["source.png", "style-reference.png", *(f"reference{i}.png" for i in range(1, 6))]:
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    monkeypatch.setattr(folder_paths, "get_input_directory", lambda: str(tmp_path))
    real_catalog = folder_paths.get_filename_list
    catalog = {
        "checkpoints": ["your-sd15-checkpoint.safetensors"],
        "text_encoders": ["your-compatible-qwen-image-encoder.safetensors"],
        "vae": ["your-qwen-image-vae.safetensors"],
    }
    monkeypatch.setattr(folder_paths, "get_filename_list", lambda kind: catalog.get(kind, real_catalog(kind)))
    monkeypatch.setattr("autocaption.nodes.encoders.list_indexes",
                        lambda: ["your-qwen3-4b/model.safetensors.index.json"])
    extension = await package.comfy_entrypoint()
    for node_type in [*(await extension.get_node_list()), StringFormat, StringMultiline,
                      BatchImagesNode, TextEncodeQwenImageEditPlus, TextGenerate]:
        monkeypatch.setitem(comfy_nodes.NODE_CLASS_MAPPINGS, node_type.define_schema().node_id, node_type)
    graph = json.loads((Path(__file__).resolve().parents[1] / "examples" / filename).read_text())
    valid, error, _, node_errors = await validate_prompt("example-check", graph, None)
    assert valid, (error, node_errors)
    # These examples are intentionally conditioning fragments; check their
    # unconnected conditioning outputs too, since queue validation only visits sinks.
    fragment_outputs = {
        "qwen_edit_conditioning.api.json": ("positive", "negative"),
        "native_shared_encoder.api.json": ("conditioning",),
    }
    if filename in fragment_outputs:
        for node_id in fragment_outputs[filename]:
            valid, errors, _ = await validate_inputs("example-check", graph, node_id, {})
            assert valid, errors


@pytest.mark.parametrize('node', [BatchCreator, BatchCreatorLarge, BatchCreatorExpanding])
async def test_generic_batches_preserve_native_conditioning_objects(node):
    first = [[torch.ones(1, 2, 3), {'pooled_output': torch.ones(1, 3)}],
             [torch.full((1, 4, 3), 2.0), {'area': (2, 2, 0, 0)}]]
    second = [[torch.zeros(1, 2, 3), {'pooled_output': torch.zeros(1, 3)}]]
    inputs = {'inputs.input0': [first], 'inputs.input1': [second]} if node is BatchCreatorExpanding else {'input_1': [first], 'input_2': [second]}
    batched = await schedule(node, **inputs)
    assert len(batched[0]) == 2 and batched[0][0] is first and batched[0][1] is second
    for values in (batched[0], [first]):
        selected = await schedule(ListItemSelector, input_data=values, index=[0])
        assert selected[0][0] is first
        conditioned = await schedule(comfy_nodes.ConditioningSetArea, conditioning=selected[0],
                                     width=[64], height=[64], x=[0], y=[0], strength=[0.5])
        assert conditioned[0][0][0][0] is first[0][0]
        assert conditioned[0][0][0][1]['strength'] == 0.5
        assert conditioned[0][0][0][1]['pooled_output'] is first[0][1]['pooled_output']
        assert len(conditioned[0][0]) == 2
        assert conditioned[0][0][1][0] is first[1][0]
        assert conditioned[0][0][1][1]['strength'] == 0.5
        assert 'strength' not in first[0][1]
        assert 'strength' not in first[1][1]


async def test_selector_preserves_latent_dictionary_and_mask_batch_axes():
    latent = {'samples': torch.ones(2, 4, 3, 5), 'noise_mask': torch.zeros(1, 3, 5)}
    selected = await schedule(ListItemSelector, input_data=[latent], index=[0])
    assert selected[0][0] is latent
    output = await schedule(comfy_nodes.LatentFromBatch, samples=selected[0], batch_index=[1], length=[1])
    assert output[0][0]['samples'].shape == (1, 4, 3, 5)
    assert output[0][0]['noise_mask'].shape == (1, 3, 5)
    masks = torch.stack([torch.full((3, 5), value) for value in (0.0, 0.5, 1.0)])
    selected = await schedule(ListItemSelector, input_data=[masks], index=[-1, 0])
    assert [tuple(mask.shape) for mask in selected[0]] == [(1, 3, 5), (1, 3, 5)]
    assert [float(mask[0, 0, 0]) for mask in selected[0]] == [1.0, 0.0]
    from comfy_extras.nodes_mask import MaskToImage
    images = await schedule(MaskToImage, mask=selected[0])
    assert [tuple(image.shape) for image in images[0]] == [(1, 3, 5, 3)] * 2
    assert [float(image[0, 0, 0, 0]) for image in images[0]] == [1.0, 0.0]
