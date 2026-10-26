"""Legacy synchronous HTTP keeps explicit credentials, proxy policy, and cleanup."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

from aiohttp import web
import pytest

from autocaption.nodes.legacy import lms


@asynccontextmanager
async def http_server(handler):
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("token,expected", [("", None), ("selected-token", "Bearer selected-token")])
async def test_legacy_http_ignores_netrc_and_preserves_no_proxy(monkeypatch, tmp_path, token, expected):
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
        monkeypatch.setenv(key, "127.0.0.1")
    async with http_server(response) as url:
        result = await asyncio.to_thread(lms.LMStudioCaptioner._post_with_interrupt,
                                         url + "/api/v0/chat/completions", {"model": "fixture"})
    assert result.status_code == 200
    assert observed == [expected]


async def test_legacy_http_preserves_explicit_proxy_and_proxy_auth(monkeypatch):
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
                                         "http://model.fixture.invalid/api/v0/chat/completions", {"model": "fixture"})
    assert result.status_code == 200
    assert observed == [("http://model.fixture.invalid/api/v0/chat/completions", "Bearer selected-token",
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


def test_legacy_transport_preserves_timeouts_and_explicit_ca_bundle(monkeypatch):
    captured = []

    def post(session, url, **kwargs):
        captured.append((session.trust_env, kwargs))
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(lms.requests.Session, "post", post)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/fixture/requests-ca.pem")
    monkeypatch.setenv("CURL_CA_BUNDLE", "/fixture/curl-ca.pem")
    lms.LMStudioCaptioner._post_with_interrupt("http://localhost:1234/api/v0/chat/completions", {})
    assert captured[0][0] is False
    assert captured[0][1]["timeout"] == (10, 120)
    assert captured[0][1]["verify"] == "/fixture/requests-ca.pem"
    assert captured[0][1]["allow_redirects"] is False


@pytest.mark.parametrize("host,port", [("user:private@localhost", 1234), ("localhost/path", 1234),
                                       ("localhost", "1234"), ("localhost", True), (1234, 1234)])
def test_legacy_endpoint_validation_precedes_configuration_and_model_changes(monkeypatch, host, port):
    events = []
    monkeypatch.setattr(lms, "save_config_settings", lambda *_: events.append("config"))
    monkeypatch.setattr(lms.model_management, "unload_all_models", lambda: events.append("release"))
    with pytest.raises(ValueError):
        lms.LMStudioCaptioner.execute("fixture [vlm]", "caption", .7, 0, host, port, False, True, "per_input")
    assert events == []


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


def test_legacy_sdk_cleanup_errors_do_not_echo_credentials(monkeypatch, caplog):
    def fail(*args):
        raise RuntimeError("private-token-from-sdk")

    monkeypatch.setattr(lms, "get_lms_client", fail)
    lms.LMStudioCaptioner._unload_model("localhost", 1234, "fixture")
    assert "private-token" not in caplog.text
    assert "authenticated lifecycle" in caplog.text
