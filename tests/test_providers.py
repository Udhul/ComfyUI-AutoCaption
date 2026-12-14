"""Provider contract tests use fixtures only: no model server or inference."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

from autocaption.core.providers import ModelConfig, ModelInfo, Provider, ProviderError, parse_parameters


IMAGE = "data:image/png;base64,cGl4ZWxz"


class Transport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    async def __call__(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@asynccontextmanager
async def http_fixture(handler):
    """Exercise actual HTTP status/decoding paths on a loopback-only fixture."""
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    async with TestServer(app) as server:
        yield str(server.make_url(""))


class ProviderContracts(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.credentials = patch.dict(os.environ, {"OPENAI_API_KEY": "test-openai", "ANTHROPIC_API_KEY": "test-anthropic"})
        self.credentials.start()
        self.addCleanup(self.credentials.stop)

    async def test_openai_responses_images_and_reasoning(self):
        transport = Transport({"output": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "summary"}]},
            {"type": "message", "content": [{"type": "output_text", "text": "caption"}]},
        ], "usage": {"output_tokens": 12}})
        provider = Provider(ModelConfig("openai", "https://api.openai.com/v1", allow_external=True, model="gpt-6-astra"), transport)
        result = await provider.generate("gpt-6-astra", "Describe", "Be brief", [IMAGE],
                                         {"temperature": .7, "top_p": .9, "top_k": 40, "seed": 7, "reasoning": "high", "max_tokens": 100})
        _, url, request = transport.calls[0]
        self.assertTrue(url.endswith("/v1/responses"))
        body = request["json"]
        self.assertEqual(body["reasoning"], {"effort": "high"})
        self.assertEqual(body["instructions"], "Be brief")
        self.assertEqual(body["max_output_tokens"], 100)
        self.assertEqual(body["input"][0]["content"][1]["image_url"], IMAGE)
        self.assertFalse(body["store"])
        self.assertFalse(set(body) & {"temperature", "top_p", "top_k", "seed"})
        self.assertEqual((result.text, result.thinking), ("caption", "summary"))
        self.assertEqual(len(result.warnings), 2)

    async def test_anthropic_current_version_and_capability_filter(self):
        transport = Transport(
            {"data": [{"id": "claude-current", "capabilities": {
                "image_input": {"supported": True},
                "thinking": {"types": {"adaptive": {"supported": True}}},
                "effort": {"max": {"supported": False}},
            }}], "has_more": False},
            {"content": [{"type": "thinking", "thinking": "thought"}, {"type": "text", "text": "caption"}]},
        )
        provider = Provider(ModelConfig("anthropic", "https://api.anthropic.com/v1", allow_external=True, model="claude-current"), transport)
        result = await provider.generate("claude-current", "Describe", "Be brief", [IMAGE], {
            "temperature": .5, "top_p": .9, "top_k": 3, "seed": 2, "reasoning": "max",
        })
        request = transport.calls[-1][2]
        self.assertEqual(request["headers"]["anthropic-version"], "2026-10-21")
        self.assertEqual(request["headers"]["Authorization"], "Bearer test-anthropic")
        body = request["json"]
        self.assertFalse(set(body) & {"temperature", "top_p", "top_k", "seed"})
        self.assertEqual(body["thinking"], {"type": "adaptive"})
        self.assertNotIn("output_config", body)
        self.assertEqual(body["messages"][0]["content"][1]["source"], {"type": "base64", "media_type": "image/png", "data": "cGl4ZWxz"})
        self.assertEqual((result.text, result.thinking), ("caption", "thought"))

    async def test_anthropic_budget_validated_before_generation(self):
        transport = Transport({"data": []})
        provider = Provider(ModelConfig("anthropic", "https://api.anthropic.com/v1", allow_external=True, model="claude"), transport)
        with self.assertRaisesRegex(ValueError, "smaller than"):
            await provider.generate("claude", "Hi", "", [], {"thinking_budget": 1024, "max_tokens": 1024})
        self.assertFalse(transport.calls)

    async def test_lmstudio_load_generate_unload_exact_instance(self):
        transport = Transport(
            {"models": [{"key": "vlm", "type": "llm", "capabilities": {"vision": True, "reasoning": {"allowed_options": ["on", "off"]}}, "loaded_instances": []}]},
            {"instance_id": "instance-42"},
            {"output": [{"type": "message", "content": "default"}]},
            {"model_instance_id": "instance-42", "output": [{"type": "reasoning", "content": "thought"}, {"type": "message", "content": "caption"}]},
            {"instance_id": "instance-42"},
        )
        provider = Provider(ModelConfig("lmstudio", model="vlm", lifecycle="managed"), transport)
        instance = await provider.load()
        with self.assertRaisesRegex(ValueError, "on, off"):
            await provider.generate(instance, "Describe", "", [], {"reasoning": "high", "drop_unsupported": False})
        fallback = await provider.generate(instance, "Describe", "", [], {"advanced": {"reasoning": "minimal", "max_tokens": 64}})
        self.assertNotIn("reasoning", transport.calls[2][2]["json"])
        self.assertIn("minimal", fallback.warnings[0])
        self.assertEqual(transport.calls[2][2]["json"]["max_output_tokens"], 64)
        result = await provider.generate(instance, "Describe", "System", [IMAGE], {
            "reasoning": "none", "max_tokens": 64, "min_p": 0.1, "repeat_penalty": 1.2, "thinking_budget": 128,
        })
        await provider.unload(result.model_id)
        body = transport.calls[3][2]["json"]
        self.assertEqual(body["input"][1], {"type": "image", "data_url": IMAGE})
        self.assertEqual(body["system_prompt"], "System")
        self.assertEqual(body["reasoning"], "off")
        self.assertEqual(body["max_output_tokens"], 64)
        self.assertEqual((body["min_p"], body["repeat_penalty"]), (0.1, 1.2))
        self.assertNotIn("thinking_budget", body)
        self.assertEqual(transport.calls[4][2]["json"], {"instance_id": "instance-42"})
        self.assertEqual(result.text, "caption")
        self.assertTrue(any("thinking_budget" in warning for warning in result.warnings))

    async def test_lmstudio_explicit_instance_never_reuses_sibling(self):
        transport = Transport({"models": [{"key": "vlm", "type": "llm", "loaded_instances": [
            {"id": "first", "config": {}}, {"id": "selected", "config": {}},
        ]}]})
        provider = Provider(ModelConfig("lmstudio", model="selected"), transport)
        self.assertEqual(await provider.load(), "selected")

    async def test_ollama_options_vision_and_thinking(self):
        transport = Transport(
            {"capabilities": ["completion", "vision", "thinking"], "thinking": {"values": ["low", "high"], "default": "low"}},
            {"message": {"content": "caption", "thinking": "thought"}},
            {"done": True},
        )
        provider = Provider(ModelConfig("ollama", model="local"), transport)
        result = await provider.generate("local", "Describe", "System", [IMAGE], {"top_k": 10, "max_tokens": 200, "reasoning": "high", "advanced": {"options": {"num_ctx": 8192}}})
        body = transport.calls[1][2]["json"]
        self.assertEqual(body["options"], {"top_k": 10, "num_predict": 200, "num_ctx": 8192})
        self.assertEqual(body["messages"][1]["images"], ["cGl4ZWxz"])
        self.assertEqual(body["think"], "high")
        self.assertEqual(result.thinking, "thought")
        await provider.unload("local")
        self.assertEqual(transport.calls[-1][2]["json"], {"model": "local", "messages": [], "stream": False, "keep_alive": 0})

    async def test_hosted_default_keys_are_restricted_to_official_origin(self):
        for name in ("openai", "anthropic"):
            transport = Transport({"data": []})
            with self.subTest(provider=name), self.assertRaisesRegex(ProviderError, "custom.*endpoint"):
                await Provider(ModelConfig(name, "https://custom.example/v1", allow_external=True), transport).list_models()
            self.assertEqual(transport.calls, [])

    async def test_http_errors_expose_only_safe_status_and_recognized_code(self):
        secret = "private prompt, test-openai, data:image/png;base64,cHJpdmF0ZQ=="
        cases = [(401, secret, secret, "API key"),
                 (400, secret, "context_length_exceeded", "context limit")]
        cases += [(400, message, secret, "Check model capabilities")
                  for message in (secret, None, 5, [secret], {"secret": secret})]
        for status, message, code, advice in cases:
            async def response(request):
                return web.json_response({"error": {"message": message, "code": code, "param": secret}}, status=status)

            with self.subTest(status=status, message_type=type(message).__name__):
                async with http_fixture(response) as url:
                    provider = Provider(ModelConfig("openai_compatible", url, "fixture"))
                    with self.assertRaises(ProviderError) as caught:
                        await provider.generate("fixture", "private prompt", "", [])
                self.assertEqual(caught.exception.status, status)
                self.assertFalse(caught.exception.request_may_be_running)
                self.assertIn(advice, str(caught.exception))
                for private in ("private prompt", "test-openai", "cHJpdmF0ZQ=="):
                    self.assertNotIn(private, str(caught.exception))

    def test_parameter_validation_and_reserved_fields(self):
        for value in ("[1]", '{"temperature":NaN}', {"top_p": 2}, {"top_k": 1.5},
                      {"advanced": {"model": "other"}}, {"advanced": {"stream": True}},
                      {"max_tokens": 64, "advanced": {"max_output_tokens": 2}},
                      {"json_schema": {"type": "object"}, "advanced": {"text": {"format": {}}}},
                      {"temperature": 0.1, "advanced": {"options": {"temperature": 1}}},
                      {"advanced": {"tools": []}}, {"unknown": 1}, {"max_tokens": 3, "max_output_tokens": 4}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_parameters(value)
        self.assertEqual(parse_parameters('{"temperature":null,"top_k":40}'), {"top_k": 40})

    def test_urls_reject_embedded_secrets_and_ambiguous_hosts(self):
        for value in ("http://user:secret@localhost", "https://host?api_key=secret", "file:///tmp/server", "localhost@host", "127.0.0.1.example.org"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Provider(ModelConfig("openai_compatible", value))

    async def test_lmstudio_mixed_batch_routes_reuse_exact_instance_and_fresh_parameters(self):
        transport = Transport(
            {"model_instance_id": "instance", "output": [{"type": "message", "content": "first"}]},
            {"choices": [{"message": {"content": "second"}}]},
            {"model_instance_id": "instance", "output": [{"type": "message", "content": "third"}]},
            {"success": True},
        )
        provider = Provider(ModelConfig("lmstudio", model="model-key"), transport)
        provider._models["model-key"] = ModelInfo("model-key", metadata={"capabilities": {
            "reasoning": {"allowed_options": ["off", "high"]},
        }})
        first = await provider.generate("model-key", "First", "One", [], {"reasoning": "high"})
        second = await provider.generate(first.model_id, "Second", "Two", [], {"seed": 42, "temperature": .4})
        third = await provider.generate(second.model_id, "Third", "Three", [], {"reasoning": "off"})
        await provider.unload(third.model_id)
        self.assertEqual([call[1].split("1234")[-1] for call in transport.calls], [
            "/api/v1/chat", "/v1/chat/completions", "/api/v1/chat", "/api/v1/models/unload",
        ])
        first_body, second_body, third_body = [call[2]["json"] for call in transport.calls[:3]]
        self.assertEqual((first_body["model"], second_body["model"], third_body["model"]), ("model-key", "instance", "instance"))
        self.assertEqual(second_body["seed"], 42)
        self.assertEqual(second_body["messages"][0]["content"], "Two")
        self.assertNotIn("seed", third_body)
        self.assertNotIn("temperature", third_body)
        self.assertEqual(third_body["reasoning"], "off")
        self.assertEqual(transport.calls[-1][2]["json"], {"instance_id": "instance"})

    async def test_refused_or_unfinished_responses_are_not_caption_successes(self):
        cases = [
            ("openai", {"status": "failed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "partial"}]}]}),
            ("openai", {"output": [{"type": "message", "content": [{"type": "refusal", "refusal": "declined"}, {"type": "output_text", "text": "partial"}]}]}),
            ("anthropic", {"stop_reason": "refusal", "content": [{"type": "text", "text": "declined"}]}),
            ("anthropic", {"stop_reason": "pause_turn", "content": [{"type": "text", "text": "working"}]}),
            ("openai_compatible", {"choices": [{"finish_reason": "content_filter", "message": {"content": "partial"}}]}),
            ("openai_compatible", {"choices": [{"message": {"refusal": "declined", "content": "partial"}}]}),
            ("openai_compatible", {"choices": [{"finish_reason": "tool_calls", "message": {"content": "working"}}]}),
        ]
        for name, response in cases:
            with self.subTest(provider=name, response=response):
                provider = Provider(ModelConfig(name, "http://127.0.0.1", "fixture", "OPENAI_API_KEY"), Transport(response))
                provider._models["fixture"] = ModelInfo("fixture")
                with self.assertRaises(ProviderError):
                    await provider.generate("fixture", "Hi", "", [])

    async def test_only_named_validation_rejections_allow_one_correction(self):
        requests = []

        async def reject(request):
            body = await request.json()
            requests.append(body)
            key = "max_tokens" if "max_tokens" in body else "temperature"
            return web.json_response({"error": {"code": "unsupported_parameter", "param": key}}, status=400)

        async with http_fixture(reject) as url:
            provider = Provider(ModelConfig("openai_compatible", url, "fixture"))
            for drop in (False, True):
                with self.assertRaises(ProviderError):
                    await provider.generate("fixture", "Hi", "", [], {
                        "max_tokens": 64, "temperature": 0.3, "drop_unsupported": drop,
                    })
        self.assertEqual(len(requests), 3)
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(requests[2].pop("max_completion_tokens"), requests[1].pop("max_tokens"))
        self.assertEqual(requests[2], requests[1])

    async def test_http_redirect_never_forwards_credentials_or_prompt(self):
        forwarded = []
        answer = {"choices": [{"message": {"content": "must not be accepted"}}]}

        async def destination(request):
            forwarded.append((request.headers.get("Authorization"), await request.read()))
            return web.json_response(answer)

        async with http_fixture(destination) as target:
            async def redirect(request):
                return web.json_response(answer, status=307, headers={"Location": target + "/redirected"})

            async with http_fixture(redirect) as source:
                provider = Provider(ModelConfig("openai_compatible", source, "fixture", "OPENAI_API_KEY"))
                with self.assertRaises(ProviderError) as caught:
                    await provider.generate("fixture", "private prompt", "", [])
        self.assertEqual(caught.exception.status, 307)
        self.assertEqual(forwarded, [])

    async def test_destination_netrc_cannot_supply_or_override_selected_credentials(self):
        observed = []

        async def response(request):
            observed.append(request.headers.get("Authorization"))
            return web.json_response({"choices": [{"message": {"content": "caption"}}]})

        with tempfile.TemporaryDirectory() as directory:
            credentials = Path(directory) / "fixture.netrc"
            credentials.write_text("machine 127.0.0.1 login unrelated password private-netrc-fixture\n")
            async with http_fixture(response) as url:
                for key in ("", "selected-api-fixture"):
                    with patch.dict(os.environ, {"NETRC": str(credentials), "AUTOCAPTION_TEST_KEY": key,
                                                 "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}):
                        provider = Provider(ModelConfig("openai_compatible", url, "fixture", "AUTOCAPTION_TEST_KEY"))
                        result = await provider.generate("fixture", "hello", "", [])
                        self.assertEqual(result.text, "caption")
        self.assertEqual(observed, [None, "Bearer selected-api-fixture"])


if __name__ == "__main__":
    unittest.main()
