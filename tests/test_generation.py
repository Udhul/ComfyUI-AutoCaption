"""Exercise generation and memory ordering through the real V3 node classes."""

import asyncio
import base64
from io import BytesIO
import json

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
import pytest
import torch

from autocaption.core import model as resource
from autocaption.core.images import image_batches, image_data_url
from autocaption.core.model import ModelHandle
from autocaption.core.providers import Generation, ModelConfig, ModelInfo, ProviderError
from autocaption.nodes import inference
from autocaption.nodes.inference import Generate, Inference
from autocaption.nodes.model import ModelLoader, UnloadModel
from autocaption.nodes.parameters import Settings
from autocaption.nodes.text_utils import TextJoiner
from autocaption.nodes.logic import TextCondition
from comfy import model_management
from comfy_execution.graph_utils import ExecutionBlocker


@pytest.fixture
def backend(monkeypatch):
    class FakeProvider:
        events = []
        failure = None
        unload_failure = False
        models = [ModelInfo("test", metadata={"loaded_instances": [{"id": "instance"}]})]

        def __init__(self, config):
            self.config = config
            self.last_model_id = ""

        async def load(self):
            self.events.append("load")
            return "instance"

        async def generate(self, model_id, prompt, system, images, parameters):
            self.events.append(("generate", model_id, prompt, system, images, parameters))
            if self.failure:
                raise self.failure
            self.last_model_id = "instance"
            return Generation("caption: " + prompt, "thinking", {"tokens": 1}, [], "instance")

        async def unload(self, model_id):
            self.events.append(("unload", model_id))
            if self.unload_failure:
                raise ProviderError("offline")

        async def list_models(self):
            return self.models

    monkeypatch.setattr(resource, "Provider", FakeProvider)
    monkeypatch.setattr(model_management, "unload_all_models", lambda: FakeProvider.events.append("release"))
    monkeypatch.setattr(model_management, "soft_empty_cache", lambda: FakeProvider.events.append("empty_cache"))
    return FakeProvider


def handle(provider="lmstudio", lifecycle="managed", model="test", base_url=""):
    return ModelHandle(ModelConfig(provider, base_url=base_url, model=model, lifecycle=lifecycle))


async def test_reusable_handle_loads_again_after_unload_and_keeps_batch_order(backend):
    shared = handle()
    for _ in range(2):
        result = await Inference.execute([shared], ["first", "second"], image=[torch.zeros(2, 4, 5, 3)],
                                         release_comfy_models=[True], unload_after_execution=[True])
        assert result.result[0] == ["caption: first", "caption: second"]
        assert len(result.result[1]) == len(result.result[2]) == 2
    assert backend.events[0:3] == ["release", "empty_cache", "load"]
    assert backend.events.count("load") == 2
    assert backend.events.count(("unload", "instance")) == 2
    assert backend.events[5] == ("unload", "instance")


async def test_shared_memory_policy_preflights_all_items_then_releases_once(backend, monkeypatch):
    device = torch.device("cuda:1")
    monkeypatch.setattr(model_management, "get_torch_device", lambda: device)
    monkeypatch.setattr(model_management, "get_free_memory", lambda dev: 5 * 1024**3)
    monkeypatch.setattr(model_management, "free_memory", lambda size, dev: backend.events.append((size, dev)))
    shared = ModelLoader.execute("lmstudio", "", "test", lifecycle="managed", unload_after_execution=True,
                                 comfy_memory={"comfy_memory": "Set free VRAM target", "free_gib": 4.5}).result[0]
    with pytest.raises(ValueError, match="reasoning.*seed"):
        await Generate.execute(shared, ["one", "two"], seed=[-1, 0], parameters=Settings.execute(reasoning="off", drop_unsupported=False).result[0])
    assert not backend.events
    await Generate.execute(shared, ["one", "two"])
    assert backend.events[:3] == [(int(4.5 * 1024**3), device), "empty_cache", "load"]
    assert backend.events[5:] == [("unload", "instance")]


async def test_remote_default_never_releases_local_memory(backend):
    result = await Inference.execute(handle("openai", "server_default", base_url="http://127.0.0.1"), "hello", unload_after_execution=True)
    assert len(backend.events) == 1
    assert backend.events[0][0] == "generate"
    assert "no model load/unload API" in json.loads(result.result[2][0])["warnings"][0]


async def test_template_preserves_json_and_settings_are_per_generation(backend):
    shared = handle()
    await Inference.execute(shared, "cat", parameters='{"temperature":0.3,"top_p":0.8}',
                            temperature=0.5, prompt_template='JSON {"subject":"{prompt}"}', system_prompt="system")
    event = backend.events[-1]
    assert event[2] == 'JSON {"subject":"cat"}'
    assert event[3] == "system"
    assert event[-1] == {"temperature": 0.5, "top_p": 0.8}
    await Inference.execute(shared, "other")
    assert backend.events[-1][-1] == {}


async def test_continue_failure_keeps_dataset_alignment_and_unloads(backend):
    backend.failure = ProviderError("bad parameter", status=400)
    result = await Inference.execute(handle(), ["one", "two"], on_error="continue", fallback_text="FAILED", unload_after_execution=True)
    assert result.result[0] == ["FAILED", "FAILED"]
    assert all(not json.loads(status)["ok"] for status in result.result[2])
    assert backend.events[-1] == ("unload", "instance")


@pytest.mark.parametrize("status,body", [(502, '{"error":"private prompt"}'), (200, "invalid JSON")])
async def test_uncertain_http_failure_does_not_retry_or_race_unload(status, body):
    requests = []

    async def respond(request):
        payload = await request.json() if request.method == "POST" else None
        requests.append((request.method, request.path, payload))
        if request.path == "/api/v1/models":
            return web.json_response({"models": [{"key": "test", "type": "llm", "loaded_instances": []}]})
        if request.path == "/api/v1/models/load":
            return web.json_response({"instance_id": "owned-instance"})
        return web.Response(status=status, text=body)

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", respond)
    async with TestServer(app) as server:
        result = await Inference.execute(handle(base_url=str(server.make_url(""))), ["private prompt", "two"],
                                         on_error="continue", fallback_text="FAILED", unload_after_execution=True)
    assert [(method, path) for method, path, _ in requests] == [
        ("GET", "/api/v1/models"), ("POST", "/api/v1/models/load"), ("POST", "/api/v1/chat"),
    ]
    assert requests[-1][2]["model"] == "owned-instance"
    assert result.result[:2] == (["FAILED", "FAILED"], ["", ""])
    statuses = [json.loads(value) for value in result.result[2]]
    assert [item["ok"] for item in statuses] == [False, False]
    assert "Skipped" in statuses[1]["error"]
    assert all("automatic unload was skipped" in " ".join(item["warnings"]) for item in statuses)
    assert "private prompt" not in " ".join(result.result[2])


async def test_stop_failure_preserves_error_and_unloads(backend):
    backend.failure = ProviderError("bad request")
    with pytest.raises(ProviderError, match="bad request"):
        await Inference.execute(handle(), "hello", unload_after_execution=True)
    assert backend.events[-1] == ("unload", "instance")


async def test_cleanup_failure_keeps_caption_and_reports_warning(backend):
    backend.unload_failure = True
    result = await Inference.execute(handle(), "hello", unload_after_execution=True)
    assert result.result[0] == ["caption: hello"]
    assert "unload failed" in json.loads(result.result[2][0])["warnings"][0]


async def test_known_instance_unloads_even_if_final_response_empty(backend):
    async def empty(self, *args):
        self.last_model_id = "instance"
        raise ProviderError("empty final text")
    backend.generate = empty
    with pytest.raises(ProviderError, match="empty final"):
        await Inference.execute(handle(lifecycle="server_default"), "hello", unload_after_execution=True)
    assert backend.events == [("unload", "instance")]


async def test_manual_unload_targets_selected_instance_without_loading(backend):
    backend.models = [ModelInfo("test", metadata={"loaded_instances": [{"id": "other"}, {"id": "instance"}]})]
    result = await UnloadModel.execute([handle(model="instance")], ["caption"])
    assert result.result[0] == ["caption"]
    assert backend.events == [("unload", "instance")]
    assert "Unloaded" in result.result[1]


async def test_manual_unload_refuses_ambiguous_siblings(backend):
    backend.models = [ModelInfo("test", metadata={"loaded_instances": [{"id": "other"}, {"id": "instance"}]})]
    result = await UnloadModel.execute([handle()], ["caption"])
    assert not backend.events
    assert "Multiple instances" in result.result[1]


async def test_interrupt_closes_pending_request_before_return(monkeypatch):
    started, closed = asyncio.Event(), asyncio.Event()
    interrupted = False

    def check():
        if interrupted:
            raise model_management.InterruptProcessingException()

    async def pending():
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    monkeypatch.setattr(model_management, "throw_exception_if_processing_interrupted", check)
    task = asyncio.create_task(resource.interruptible(pending()))
    await started.wait()
    interrupted = True
    with pytest.raises(model_management.InterruptProcessingException):
        await task
    assert closed.is_set()


async def test_waiting_for_shared_model_is_interruptible(monkeypatch):
    lock = asyncio.Lock()
    await lock.acquire()
    checks = 0

    def check():
        nonlocal checks
        checks += 1
        if checks > 1:
            raise model_management.InterruptProcessingException()

    monkeypatch.setattr(model_management, "throw_exception_if_processing_interrupted", check)
    with pytest.raises(model_management.InterruptProcessingException):
        async with resource.interruptible_lock(lock):
            pytest.fail("must not enter locked session")
    assert lock.locked()
    lock.release()


def test_model_loader_is_configuration_only_and_manual_model_wins(backend):
    output = ModelLoader.execute("lmstudio", "", "old", model_override="chosen")
    assert output.result[0].config.model == "chosen"
    assert backend.events == []
    assert ModelLoader.validate_inputs("discovered-later") is True


@pytest.mark.parametrize("values", [
    {"temperature": float("nan")}, {"seed": 1.5},
    {"parameters": '{"temperature":0.1,"temperature":0.9}'},
    {"prompt_template": ["{prompt}", 7]}, {"system_prompt": {}},
    {"fallback_text": False}, {"release_comfy_models": "false"},
])
async def test_generation_config_errors_precede_provider_or_memory_operations(backend, values):
    with pytest.raises(ValueError):
        await Inference.execute(handle(), "caption", **{"release_comfy_models": True, **values})
    assert not backend.events


def test_nested_schema_errors_are_reported_before_inference():
    for schema in ['{"properties":{"prompt":{},"prompt":{}}}', '{"response_format":{}}']:
        with pytest.raises(ValueError, match="duplicate|wrapper"):
            Settings.execute(output={"output": "json_schema", "schema": schema})


def test_loader_rejects_ambiguous_or_nonfinite_load_settings():
    for options in ['{"context_length":2048,"context_length":4096}', '{"context_length":NaN}']:
        with pytest.raises(ValueError):
            ModelLoader.execute("lmstudio", "", "model", lifecycle="managed", load_options=options)


async def test_manual_unload_rejects_multiple_connections_before_accessing_server(backend):
    with pytest.raises(ValueError, match="exactly one"):
        await UnloadModel.execute([handle(), handle()], ["caption"])
    assert not backend.events


def test_joiner_does_not_silently_discard_multiple_separators():
    with pytest.raises(ValueError, match="one separator"):
        TextJoiner.execute(["cat", "dog"], [",", "\n"])


def test_image_contract_errors_are_actionable_before_provider_work():
    import numpy as np

    with pytest.raises(ValueError, match="ComfyUI"):
        image_batches(np.zeros((1, 4, 5, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="floating-point"):
        image_data_url(torch.zeros((4, 5, 3), dtype=torch.uint8))


async def test_prompt_variations_encode_the_repeated_reference_group_only_once(backend, monkeypatch):
    calls = []

    def encode(image):
        calls.append(tuple(image.shape))
        return image_data_url(image)

    monkeypatch.setattr(inference, "image_data_url", encode)
    images = torch.zeros(2, 4, 5, 3)
    images[0, :, :, 0] = 1
    images[1, :, :, 1] = 1
    output = await Generate.execute(handle("openai_compatible", "server_default"), ["one", "two", "three"],
                                    image=images, inference_mode="per_batch")
    assert output.result[0] == ["caption: one", "caption: two", "caption: three"]
    assert calls == [(4, 5, 3), (4, 5, 3)]
    for _, _, prompt, _, urls, _ in backend.events:
        pixels = []
        for url in urls:
            with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
                assert image.format == "PNG" and image.size == (5, 4)
                pixels.append(image.getpixel((0, 0)))
        assert pixels == [(255, 0, 0), (0, 255, 0)], prompt


async def test_image_preparation_failure_does_not_reuse_a_partial_group(backend, monkeypatch):
    calls = 0

    def encode(image):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ValueError("fixture image failure")
        return f"data:image/png;base64,fixture{calls}"

    monkeypatch.setattr(inference, "image_data_url", encode)
    output = await Generate.execute(handle("openai_compatible", "server_default"), ["one", "two"], image=torch.zeros(2, 4, 5, 3),
                                    inference_mode="per_batch", on_error="continue")
    assert calls == 4
    assert [json.loads(status)["ok"] for status in output.result[2]] == [False, True]
    assert backend.events[0][4] == ["data:image/png;base64,fixture3", "data:image/png;base64,fixture4"]


def test_image_conversion_handles_noncontiguous_and_rejects_nonfinite():
    pixels = torch.tensor([[[1., 0., .5], [0., .25, 1.], [-1., 2., 0.]],
                           [[.25, .5, .75], [1., 1., 1.], [0., 0., 0.]]]).transpose(0, 1)
    assert not pixels.is_contiguous()
    header, encoded = image_data_url(pixels).split(",", 1)
    assert header == "data:image/png;base64"
    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
        assert (image.format, image.mode, image.size) == ("PNG", "RGB", (2, 3))
        assert [image.getpixel((x, y)) for y in range(3) for x in range(2)] == [
            (255, 0, 128), (64, 128, 191), (0, 64, 255), (255, 255, 255), (0, 255, 0), (0, 0, 0),
        ]
    with pytest.raises(ValueError, match="NaN"):
        image_data_url(torch.full((4, 5, 3), float("nan")))


def test_text_condition_output_is_standard_boolean():
    assert TextCondition.execute("Cat", "cat").result == (True,)
    assert TextCondition.execute("cat", "^c.t$", "regex").result == (True,)
    with pytest.raises(ValueError, match="regular expression"):
        TextCondition.execute("cat", "[", "regex")


async def test_empty_dataset_page_does_not_generate_text_or_touch_models(backend):
    result = await Inference.execute(handle(), ["caption this"], image=[])
    assert all(len(output) == 1 and isinstance(output[0], ExecutionBlocker) and output[0].message is None for output in result.result)
    assert backend.events == []
    result = await Inference.execute(handle(), [], image=[torch.zeros(1, 2, 2, 3)])
    assert all(len(output) == 1 and isinstance(output[0], ExecutionBlocker) and output[0].message is None for output in result.result)
    assert backend.events == []


async def test_prompt_controls_repeat_last_without_mutating_shared_connection(backend):
    output = await Inference.execute(
        handle(), ["cat", "dog", "bird"], system_prompt=["first system", "second system"],
        prompt_template=["A:{prompt}", "B:{prompt}"],
        parameters=['{"top_p":0.2}', '{"top_p":0.8}'], temperature=[0.1, 0.9], seed=[1, 2, 3],
    )
    calls = [event for event in backend.events if isinstance(event, tuple) and event[0] == "generate"]
    assert output.result[0] == ["caption: A:cat", "caption: B:dog", "caption: B:bird"]
    assert [event[3] for event in calls] == ["first system", "second system", "second system"]
    assert [event[-1] for event in calls] == [
        {"top_p": 0.2, "temperature": 0.1, "seed": 1},
        {"top_p": 0.8, "temperature": 0.9, "seed": 2},
        {"top_p": 0.8, "temperature": 0.9, "seed": 3},
    ]
    assert backend.events.count("load") == 1


async def test_parameter_batch_produces_variations_with_one_prompt(backend):
    output = await Inference.execute(handle(), "subject", seed=[1, 2, 3])
    assert len(output.result[0]) == 3
    assert [event[-1]["seed"] for event in backend.events if isinstance(event, tuple)] == [1, 2, 3]


async def test_grouped_rejects_ambiguous_control_lists_before_loading(backend):
    with pytest.raises(ValueError, match="one request"):
        await Inference.execute(handle(), ["cat", "dog"], inference_mode="grouped", seed=[1, 2])
    assert backend.events == []


async def test_empty_reference_group_preserves_error_alignment(backend):
    output = await Inference.execute(handle(), ["a", "b"],
                                     image=[torch.zeros(0, 2, 2, 3), torch.zeros(1, 2, 2, 3)],
                                     inference_mode="per_batch", on_error="continue")
    assert output.result[0] == ["", "caption: b"]
    assert not json.loads(output.result[2][0])["ok"]
    assert len([event for event in backend.events if isinstance(event, tuple)]) == 1


async def test_fallback_text_does_not_expand_successful_request_count(backend):
    result = await Inference.execute(handle(), "one request", fallback_text=["a", "b", "c"])
    assert result.result[0] == ["caption: one request"]
    assert len([event for event in backend.events if isinstance(event, tuple)]) == 1


async def test_interruption_is_checked_between_reference_images(backend, monkeypatch):
    from autocaption.nodes import inference
    encoded = []
    interrupted = False

    def check():
        if interrupted:
            raise model_management.InterruptProcessingException()

    def encode(image):
        nonlocal interrupted
        encoded.append(image)
        interrupted = True
        return "data:image/png;base64,AA=="

    monkeypatch.setattr(model_management, "throw_exception_if_processing_interrupted", check)
    monkeypatch.setattr(inference, "image_data_url", encode)
    with pytest.raises(model_management.InterruptProcessingException):
        await Inference.execute(handle(), "compare", image=torch.zeros(3, 2, 2, 3),
                                inference_mode="grouped", unload_after_execution=True)
    assert len(encoded) == 1
    assert not any(isinstance(event, tuple) and event[0] == "generate" for event in backend.events)
    assert backend.events[-1] == ("unload", "instance")


@pytest.mark.parametrize("operation", ["load", "generate"])
async def test_interrupt_during_provider_work_skips_unload(backend, monkeypatch, operation):
    started, closed = asyncio.Event(), asyncio.Event()
    interrupted = False

    def check():
        if interrupted:
            raise model_management.InterruptProcessingException()

    async def pending(self, *args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    monkeypatch.setattr(model_management, "throw_exception_if_processing_interrupted", check)
    monkeypatch.setattr(backend, operation, pending)
    task = asyncio.create_task(Inference.execute(handle(), "caption", unload_after_execution=True))
    await started.wait()
    interrupted = True
    with pytest.raises(model_management.InterruptProcessingException):
        await task
    assert closed.is_set()
    assert not any(isinstance(event, tuple) and event[0] == "unload" for event in backend.events)


async def test_manual_unload_ignores_malformed_optional_instance_metadata(backend):
    backend.models = [ModelInfo("other", metadata={"loaded_instances": None}),
                      ModelInfo("test", metadata={"loaded_instances": [None, {"id": 7}, {"id": "instance"}]})]
    result = await UnloadModel.execute([handle()], ["caption"])
    assert "Unloaded" in result.result[1]
    assert backend.events == [("unload", "instance")]


async def test_ollama_local_validation_failure_does_not_unload_an_unused_model(backend):
    with pytest.raises(ValueError, match="nonempty prompt"):
        await Inference.execute(handle("ollama", "server_default"), " ", unload_after_execution=True)
    assert backend.events == []
    result = await Inference.execute(handle("ollama", "server_default"), "caption",
                                    image=torch.full((1, 2, 2, 3), float("nan")),
                                    unload_after_execution=True, on_error="continue")
    assert backend.events == []
    status = json.loads(result.result[2][0])
    assert not status["ok"] and status["warnings"] == []


async def test_ollama_completed_request_failure_still_unloads_the_used_model(backend, monkeypatch):
    async def failed(self, model_id, *args):
        self.last_model_id = model_id
        raise ProviderError("fixture completed request failure", status=400)

    monkeypatch.setattr(backend, "generate", failed)
    with pytest.raises(ProviderError, match="completed request failure"):
        await Inference.execute(handle("ollama", "server_default"), "caption", unload_after_execution=True)
    assert backend.events == [("unload", "test")]


@pytest.mark.parametrize("second_url", ["http://localhost:1234/v1", "http://127.0.0.1:1234/api/v1/"])
async def test_endpoint_aliases_keep_whole_batches_and_cleanup_serialized(backend, monkeypatch, second_url):
    started, release = asyncio.Event(), asyncio.Event()
    generate = backend.generate

    async def paused(self, model_id, prompt, *args):
        if prompt == "first":
            started.set()
            await release.wait()
        return await generate(self, model_id, prompt, *args)

    monkeypatch.setattr(backend, "generate", paused)
    first = asyncio.create_task(Inference.execute(handle(base_url="http://localhost:1234/v1"),
                                                 ["first", "first-next"], unload_after_execution=True))
    await asyncio.wait_for(started.wait(), 1)
    second = asyncio.create_task(Inference.execute(handle(base_url=second_url), ["second", "second-next"],
                                                  unload_after_execution=True))
    try:
        # Exceed a lock polling interval: contention must wait, not fail or load.
        await asyncio.sleep(0.15)
        assert backend.events == ["load"]
        release.set()
        await asyncio.wait_for(asyncio.gather(first, second), 1)
    finally:
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)
    events = [event[2] if isinstance(event, tuple) and event[0] == "generate" else event for event in backend.events]
    assert events == ["load", "first", "first-next", ("unload", "instance"),
                      "load", "second", "second-next", ("unload", "instance")]


async def test_cancelled_waiter_neither_touches_server_nor_poisons_endpoint_lock(backend, monkeypatch):
    started, release = asyncio.Event(), asyncio.Event()
    generate = backend.generate

    async def paused(self, *args):
        started.set()
        await release.wait()
        return await generate(self, *args)

    monkeypatch.setattr(backend, "generate", paused)
    first = asyncio.create_task(Inference.execute(handle(), "active", unload_after_execution=True))
    await asyncio.wait_for(started.wait(), 1)
    waiting = asyncio.create_task(Inference.execute(handle(), "cancelled", unload_after_execution=True))
    try:
        await asyncio.sleep(0.15)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert backend.events == ["load"]
    finally:
        release.set()
        await asyncio.gather(first, waiting, return_exceptions=True)
    await asyncio.wait_for(Inference.execute(handle(), "later", unload_after_execution=True), 1)
    assert backend.events.count("load") == 2
    assert backend.events.count(("unload", "instance")) == 2
    assert [event[2] for event in backend.events if isinstance(event, tuple) and event[0] == "generate"] == ["active", "later"]


async def test_native_cache_keeps_distinct_generate_nodes_independent(monkeypatch):
    import nodes
    from autocaption.nodes.legacy.lms import LMStudioCaptioner
    from comfy_execution.caching import CacheKeySetInputSignature
    from comfy_execution.graph import DynamicPrompt

    class Unchanged:
        async def get(self, node_id):
            return False

    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AutoCaptionModelLoader", ModelLoader)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AutoCaptionGenerate", Generate)
    monkeypatch.setitem(nodes.NODE_CLASS_MAPPINGS, "AutoCaptionLMStudioCaptioner", LMStudioCaptioner)
    ModelLoader.INPUT_TYPES()
    Generate.INPUT_TYPES()
    LMStudioCaptioner.INPUT_TYPES()
    graph = DynamicPrompt({
        "model": {"class_type": "AutoCaptionModelLoader", "inputs": {"provider": "openai_compatible", "model": "fixture"}},
        "first": {"class_type": "AutoCaptionGenerate", "inputs": {"model_proxy": ["model", 0], "prompt": "same"}},
        "second": {"class_type": "AutoCaptionGenerate", "inputs": {"model_proxy": ["model", 0], "prompt": "same"}},
        "legacy_first": {"class_type": "AutoCaptionLMStudioCaptioner", "inputs": {"model_name": "fixture [llm]", "message": "same"}},
        "legacy_second": {"class_type": "AutoCaptionLMStudioCaptioner", "inputs": {"model_name": "fixture [llm]", "message": "same"}},
    })
    node_ids = ["model", "first", "second", "legacy_first", "legacy_second"]
    keys = CacheKeySetInputSignature(graph, node_ids, Unchanged())
    await keys.add_keys(node_ids)
    assert keys.get_data_key("first") != keys.get_data_key("second")
    assert keys.get_data_key("legacy_first") != keys.get_data_key("legacy_second")
    # A new queue still reuses an unchanged node's prior successful result.
    next_queue = CacheKeySetInputSignature(graph, node_ids, Unchanged())
    await next_queue.add_keys(node_ids)
    assert keys.get_data_key("first") == next_queue.get_data_key("first")
