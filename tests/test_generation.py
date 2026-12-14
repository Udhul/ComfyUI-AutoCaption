"""Exercise generation and memory ordering through the real V3 node classes."""

import asyncio
import json

from aiohttp import web
from aiohttp.test_utils import TestServer
import pytest
import torch

from autocaption.core import model as resource
from autocaption.core.model import ModelHandle
from autocaption.core.providers import Generation, ModelConfig, ModelInfo
from autocaption.nodes.inference import Generate, Inference
from autocaption.nodes.model import ModelLoader, UnloadModel
from autocaption.nodes.parameters import Settings
from comfy import model_management


@pytest.fixture
def backend(monkeypatch):
    class FakeProvider:
        events = []
        models = [ModelInfo("test", metadata={"loaded_instances": [{"id": "instance"}]})]

        def __init__(self, config):
            self.config = config
            self.last_model_id = ""

        async def load(self):
            self.events.append("load")
            return "instance"

        async def generate(self, model_id, prompt, system, images, parameters):
            self.events.append(("generate", model_id, prompt, system, images, parameters))
            self.last_model_id = "instance"
            return Generation("caption: " + prompt, "thinking", {"tokens": 1}, [], "instance")

        async def unload(self, model_id):
            self.events.append(("unload", model_id))

        async def list_models(self):
            return self.models

    monkeypatch.setattr(resource, "Provider", FakeProvider)
    monkeypatch.setattr(model_management, "unload_all_models", lambda: FakeProvider.events.append("release"))
    monkeypatch.setattr(model_management, "soft_empty_cache", lambda: FakeProvider.events.append("empty_cache"))
    return FakeProvider


def handle(provider="lmstudio", lifecycle="managed", model="test", base_url=""):
    return ModelHandle(ModelConfig(provider, base_url=base_url, model=model, lifecycle=lifecycle))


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


async def test_manual_unload_refuses_ambiguous_siblings(backend):
    backend.models = [ModelInfo("test", metadata={"loaded_instances": [{"id": "other"}, {"id": "instance"}]})]
    result = await UnloadModel.execute([handle()], ["caption"])
    assert not backend.events
    assert "Multiple instances" in result.result[1]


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


@pytest.mark.parametrize("second_url", ["localhost", "127.0.0.1:1234/api/v1/"])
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
