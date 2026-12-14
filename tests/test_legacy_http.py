"""Legacy synchronous HTTP keeps explicit credentials, proxy policy, and cleanup."""

import asyncio
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from aiohttp import web
from aiohttp.test_utils import TestServer
import pytest

from autocaption.nodes.legacy import lms


@asynccontextmanager
async def http_server(handler):
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    async with TestServer(app) as server:
        yield str(server.make_url(""))


@pytest.mark.parametrize("token,expected", [("", None), ("selected-token", "Bearer selected-token")])
async def test_legacy_local_http_bypasses_proxies_and_netrc(monkeypatch, tmp_path, token, expected):
    observed = []

    async def response(request):
        observed.append(request.headers.get("Authorization"))
        return web.json_response({"choices": [{"message": {"content": "fixture"}}]})

    credentials = tmp_path / "fixture.netrc"
    credentials.write_text("machine 127.0.0.1 login unrelated password private-netrc\n")
    monkeypatch.setenv("NETRC", str(credentials))
    monkeypatch.setenv("LM_API_TOKEN", token)
    for key in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(key, "http://127.0.0.1:9")
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(key, "")
    async with http_server(response) as url:
        result = await asyncio.to_thread(lms.LMStudioCaptioner._post_with_interrupt,
                                         url + "/api/v0/chat/completions", {"model": "fixture"})
    assert result.status_code == 200
    assert observed == [expected]


async def test_external_proxy_auth_never_forwards_local_token(monkeypatch):
    observed = []

    async def proxy(request):
        observed.append((request.raw_path, request.headers.get("Authorization"),
                         request.headers.get("Proxy-Authorization")))
        return web.json_response({"choices": [{"message": {"content": "fixture"}}]})

    monkeypatch.setenv("LM_API_TOKEN", "selected-token")
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(key, "")
    async with http_server(proxy) as url:
        proxy_url = url.replace("http://", "http://proxy-user:proxy-pass@", 1)
        for key in ("HTTP_PROXY", "http_proxy"):
            monkeypatch.setenv(key, proxy_url)
        result = await asyncio.to_thread(lms.LMStudioCaptioner._post_with_interrupt,
                                         "http://model.fixture.invalid/api/v0/chat/completions", {"model": "fixture"}, True)
    assert result.status_code == 200
    assert observed == [("http://model.fixture.invalid/api/v0/chat/completions", None,
                         "Basic cHJveHktdXNlcjpwcm94eS1wYXNz")]


async def test_legacy_post_redirect_does_not_replay_credentials_or_payload(monkeypatch):
    forwarded = []

    async def destination(request):
        forwarded.append(await request.read())
        return web.json_response({})

    monkeypatch.setenv("LM_API_TOKEN", "selected-token")
    monkeypatch.setattr(lms, "save_config_settings", lambda *_: None)
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(key, "127.0.0.1")
    async with http_server(destination) as target:
        async def redirect(request):
            return web.json_response({"choices": [{"message": {"content": "rejected caption"}}]},
                                     status=307, headers={"Location": target + "/redirected"})

        async with http_server(redirect) as source:
            with pytest.raises(RuntimeError, match="redirected.*not replayed"):
                await asyncio.to_thread(lms.LMStudioCaptioner.execute,
                                        "fixture [vlm]", "private-fixture", .7, 0, "127.0.0.1",
                                        urlsplit(source).port, False, False, "per_input")
    assert forwarded == []


@pytest.mark.parametrize("token,message", [("private\ncredential", "newline"), ("private\tcredential", "control character"),
                                          ("private\u2603credential", "ASCII")])
def test_legacy_invalid_credential_precedes_configuration_and_model_changes(monkeypatch, token, message):
    events = []
    monkeypatch.setenv("LM_API_TOKEN", token)
    monkeypatch.setattr(lms, "save_config_settings", lambda *_: events.append("config"))
    monkeypatch.setattr(lms.model_management, "unload_all_models", lambda: events.append("release"))
    with pytest.raises(ValueError, match=message) as caught:
        lms.LMStudioCaptioner.execute("fixture [vlm]", "caption", .7, 0, "localhost", 1234, False, True, "per_input")
    assert "private" not in str(caught.value)
    assert events == []
