"""Exercise generation and memory ordering through the real V3 node classes."""

import asyncio
import json

import pytest
import torch

from autocaption.core import model as resource
from autocaption.core.images import image_data_url
from autocaption.core.model import ModelHandle
from autocaption.core.providers import Generation, ModelConfig, ModelInfo, ProviderError
from autocaption.nodes.inference import Inference, request_groups
from autocaption.nodes.model import ModelLoader, UnloadModel
from autocaption.nodes.parameters import GenerationSettings
from autocaption.nodes.logic import TextCondition
from comfy import model_management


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


async def test_remote_default_never_releases_local_memory(backend):
    result = await Inference.execute(handle("openai", "server_default"), "hello", unload_after_execution=True)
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


async def test_uncertain_failure_does_not_retry_or_race_unload(backend):
    backend.failure = ProviderError("timeout", request_may_be_running=True)
    result = await Inference.execute(handle(), ["one", "two"], on_error="continue", unload_after_execution=True)
    assert len([event for event in backend.events if isinstance(event, tuple) and event[0] == "generate"]) == 1
    assert not any(isinstance(event, tuple) and event[0] == "unload" for event in backend.events)
    assert "Skipped" in json.loads(result.result[2][1])["error"]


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


async def test_endpoint_aliases_share_resource_lock():
    first = handle(base_url="http://localhost:1234/")
    second = handle(base_url="http://localhost:1234/api/v1")
    assert resource.endpoint_lock(first.config) is resource.endpoint_lock(second.config)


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


def test_settings_defaults_do_not_override_provider():
    assert json.loads(GenerationSettings.execute().result[0]) == {"advanced": {}}
    settings = json.loads(GenerationSettings.execute(temperature=0.5, max_tokens=512).result[0])
    assert settings["temperature"] == 0.5
    assert settings["max_tokens"] == 512
    with pytest.raises(ValueError, match="cannot override"):
        GenerationSettings.execute(advanced='{"model":"other"}')


def test_batch_groups_repeat_last_and_group_images():
    assert request_groups(["a", "b", "c"], [1, 2], "per_input") == [("a", [1]), ("b", [2]), ("c", [2])]
    assert request_groups(["a", "b"], [1, 2], "grouped") == [("a\n\nb", [1, 2])]


def test_image_conversion_handles_noncontiguous_and_rejects_nonfinite():
    assert image_data_url(torch.zeros(4, 5, 3).transpose(0, 1)).startswith("data:image/png;base64,")
    with pytest.raises(ValueError, match="NaN"):
        image_data_url(torch.full((4, 5, 3), float("nan")))


def test_text_condition_output_is_standard_boolean():
    assert TextCondition.execute("Cat", "cat").result == (True,)
    assert TextCondition.execute("cat", "^c.t$", "regex").result == (True,)
    with pytest.raises(ValueError, match="regular expression"):
        TextCondition.execute("cat", "[", "regex")


async def test_empty_dataset_page_does_not_generate_text_or_touch_models(backend):
    result = await Inference.execute(handle(), ["caption this"], image=[])
    assert result.result == ([], [], [])
    assert backend.events == []
    result = await Inference.execute(handle(), [], image=[torch.zeros(1, 2, 2, 3)])
    assert result.result == ([], [], [])
    assert backend.events == []
