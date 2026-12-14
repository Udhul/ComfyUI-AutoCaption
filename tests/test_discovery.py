"""Discovery stays optional, bounded, and independent from saved model choices."""

import asyncio
import json

import pytest

from autocaption.core import discovery
from autocaption.core.providers import ProviderError


class Request:
    def __init__(self, payload, content_type="application/json"):
        self.payload = payload
        self.content_type = content_type

    async def json(self, **kwargs):
        return self.payload


def test_provider_errors_never_expose_raw_messages(monkeypatch):
    class BrokenProvider:
        def __init__(self, config):
            pass

        async def list_models(self):
            raise ProviderError("raw-token credentials", status=401)

    monkeypatch.setattr(discovery, "Provider", BrokenProvider)
    response = asyncio.run(discovery.discover_models(Request({})))
    body = json.loads(response.text)
    assert response.status == 502
    assert "Authentication failed" in body["error"]
    assert "raw-token" not in json.dumps(body)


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


@pytest.mark.parametrize("handler", [discovery.discover_models, discovery.discover_legacy_models])
def test_discovery_rejects_simple_cross_origin_form_requests(monkeypatch, handler):
    monkeypatch.setattr(discovery, "Provider", lambda *_: pytest.fail("unexpected provider access"))
    response = asyncio.run(handler(Request({}, content_type="text/plain")))
    assert response.status == 415


@pytest.mark.parametrize("handler", [discovery.discover_models, discovery.discover_legacy_models])
@pytest.mark.parametrize("body", ['{"provider":"lmstudio","provider":"openai"}',
                                  '{"port":NaN}', '[' * 2000 + '0' + ']' * 2000])
async def test_discovery_rejects_ambiguous_or_invalid_json_before_provider_access(monkeypatch, handler, body):
    monkeypatch.setattr(discovery, "Provider", lambda *_: pytest.fail("unexpected provider access"))

    class RawRequest(Request):
        async def json(self, *, loads):
            return loads(body)

    response = await handler(RawRequest(None))
    assert response.status == 400
