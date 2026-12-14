"""Discovery stays optional, bounded, and independent from saved model choices."""

import asyncio
import json

import pytest

from autocaption.core import discovery
from autocaption.core.providers import ModelInfo, ProviderError


class Request:
    def __init__(self, payload, content_type="application/json"):
        self.payload = payload
        self.content_type = content_type

    async def json(self, **kwargs):
        return self.payload


def discover(payload):
    response = asyncio.run(discovery.discover_models(Request(payload)))
    return response.status, json.loads(response.text)


def stub_provider(monkeypatch, models):
    configs = []

    class StubProvider:
        def __init__(self, config):
            configs.append(config)

        async def list_models(self):
            return models

    monkeypatch.setattr(discovery, "Provider", StubProvider)
    return configs


def test_models_are_deduplicated_and_metadata_is_private(monkeypatch):
    configs = stub_provider(monkeypatch, [
        ModelInfo("vision", "Vision", True, {"secret": "must-not-leak"}),
        ModelInfo("unknown", "Unknown"),
        ModelInfo("vision", "Vision", True, {"capabilities": {"reasoning": {"allowed_options": ["off", "on", "private"]}}}),
    ])
    status, body = discover({"provider": "lmstudio", "base_url": "http://localhost:1234"})
    assert status == 200
    assert body == {"models": [
        {"id": "vision", "name": "Vision", "vision": True, "reasoning": ["off", "on"]},
        {"id": "unknown", "name": "Unknown", "vision": None},
    ]}
    assert configs[0].timeout == 10
    assert configs[0].model == ""


def test_vision_filter_keeps_unknown_capabilities(monkeypatch):
    stub_provider(monkeypatch, [ModelInfo("text", vision=False), ModelInfo("vision", vision=True), ModelInfo("unknown")])
    status, body = discover({"vision_only": True})
    assert status == 200
    assert [model["id"] for model in body["models"]] == ["vision", "unknown"]


@pytest.mark.parametrize("payload", [[], {"provider": []}, {"provider": "missing"}, {"base_url": None},
                                      {"api_key_env": "raw-token/value"}, {"vision_only": "false"}])
def test_invalid_settings_never_make_provider_calls(monkeypatch, payload):
    configs = stub_provider(monkeypatch, [])
    status, body = discover(payload)
    assert status == 400
    assert body["models"] == []
    assert configs == []


def test_endpoint_rejects_url_credentials():
    status, body = discover({"base_url": "http://username:secret@localhost:1234"})
    assert status == 400
    assert "secret" not in json.dumps(body)


def test_provider_errors_never_expose_raw_messages(monkeypatch):
    class BrokenProvider:
        def __init__(self, config):
            pass

        async def list_models(self):
            raise ProviderError("raw-token credentials", status=401)

    monkeypatch.setattr(discovery, "Provider", BrokenProvider)
    status, body = discover({})
    assert status == 502
    assert "Authentication failed" in body["error"]
    assert "raw-token" not in json.dumps(body)


def test_discovery_timeout_cancels_request(monkeypatch):
    cancelled = []

    class SlowProvider:
        def __init__(self, config):
            pass

        async def list_models(self):
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.append(True)

    monkeypatch.setattr(discovery, "Provider", SlowProvider)
    monkeypatch.setattr(discovery, "DISCOVERY_TIMEOUT", 0.01)
    status, body = discover({})
    assert status == 504
    assert "timed out" in body["error"]
    assert cancelled == [True]


async def test_offline_policy_protects_cached_connections_and_both_discovery_routes(monkeypatch):
    from comfy.cli_args import args
    from autocaption.core.providers import ModelConfig, Provider
    from autocaption.nodes.legacy.lms import LMStudioCaptioner

    url = "https://models.example.invalid"
    for provider in ("openai", "anthropic"):
        with pytest.raises(ValueError, match="explicit server URL"):
            ModelConfig(provider, allow_external=True)
    with pytest.raises(ValueError, match="blocked"):
        ModelConfig("lmstudio", url)

    async def no_transport(*args, **kwargs):
        pytest.fail("A blocked request reached the transport")

    cached = Provider(ModelConfig("lmstudio", url, allow_external=True), no_transport)
    monkeypatch.setattr(args, "offline", True, raising=False)
    for operation in (cached.list_models, cached.load, lambda: cached.unload("fixture"),
                      lambda: cached.generate("fixture", "private", "", [])):
        with pytest.raises(ValueError, match="offline policy"):
            await operation()
    with pytest.raises(ValueError, match="offline policy"):
        LMStudioCaptioner.execute("fixture [vlm]", "private", 0.1, 0, "models.example.invalid",
                                  1234, False, True, "per_input", allow_external=True)
    for handler, payload in [(discovery.discover_models, {"base_url": url}),
                             (discovery.discover_legacy_models, {"host": "models.example.invalid"})]:
        response = await handler(Request(dict(payload, allow_external=True)))
        assert response.status == 403 and "offline policy" in response.text


def test_legacy_discovery_preserves_model_labels(monkeypatch):
    configs = stub_provider(monkeypatch, [
        ModelInfo("vision", metadata={"type": "vlm"}),
        ModelInfo("text", metadata={"type": "llm"}),
        ModelInfo("embedding", metadata={"type": "embeddings"}),
    ])
    response = asyncio.run(discovery.discover_legacy_models(Request({"host": "localhost", "port": 1235})))
    assert response.status == 200
    assert [model["id"] for model in json.loads(response.text)["models"]] == ["vision [vlm]", "text [llm]"]
    assert configs[0].base_url == "http://127.0.0.1:1235/api/v0"


@pytest.mark.parametrize("payload", [{"host": "user:secret@host"}, {"host": "host/path"}, {"port": 0}, {"port": True}])
def test_invalid_legacy_endpoint_is_rejected(payload):
    response = asyncio.run(discovery.discover_legacy_models(Request(payload)))
    assert response.status == 400


@pytest.mark.parametrize("handler", [discovery.discover_models, discovery.discover_legacy_models])
def test_discovery_rejects_simple_cross_origin_form_requests(monkeypatch, handler):
    configs = stub_provider(monkeypatch, [])
    response = asyncio.run(handler(Request({}, content_type="text/plain")))
    assert response.status == 415
    assert configs == []


@pytest.mark.parametrize("handler", [discovery.discover_models, discovery.discover_legacy_models])
@pytest.mark.parametrize("body", ['{"provider":"lmstudio","provider":"openai"}',
                                  '{"port":NaN}', '[' * 2000 + '0' + ']' * 2000])
async def test_discovery_rejects_ambiguous_or_invalid_json_before_provider_access(monkeypatch, handler, body):
    configs = stub_provider(monkeypatch, [])

    class RawRequest(Request):
        async def json(self, *, loads):
            return loads(body)

    response = await handler(RawRequest(None))
    assert response.status == 400
    assert configs == []
