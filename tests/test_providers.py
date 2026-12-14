"""Provider contract tests use fixtures only: no model server or inference."""

import asyncio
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

    async def test_openai_required_reasoning_does_not_send_none(self):
        transport = Transport({"output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]})
        result = await Provider(ModelConfig("openai", "https://api.openai.com/v1", allow_external=True, model="gpt-6.1-sol"), transport).generate("gpt-6.1-sol", "Hi", "", [], {"reasoning": "off", "temperature": .5})
        body = transport.calls[-1][2]["json"]
        self.assertNotIn("reasoning", body)
        self.assertNotIn("temperature", body)
        self.assertTrue(result.warnings)

    async def test_openai_compatible_minimal_defaults_and_custom_base(self):
        transport = Transport({"choices": [{"message": {"content": "caption", "reasoning_content": "thought"}}]})
        provider = Provider(ModelConfig("openai_compatible", "http://localhost:8000/custom/v1", "local"), transport)
        result = await provider.generate("local", "Hi", "", [], {})
        body = transport.calls[0][2]["json"]
        self.assertEqual(body, {"model": "local", "messages": [{"role": "user", "content": "Hi"}], "stream": False})
        self.assertEqual(transport.calls[0][1], "http://127.0.0.1:8000/custom/v1/chat/completions")
        self.assertEqual(result.thinking, "thought")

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

    async def test_anthropic_pagination_and_retired_filter(self):
        transport = Transport(
            {"data": [{"id": "first", "capabilities": {"image_input": {"supported": True}}}], "has_more": True, "last_id": "first"},
            {"data": [{"id": "retired", "lifecycle": "retired"}, {"id": "second"}], "has_more": False},
        )
        models = await Provider(ModelConfig("anthropic", "https://api.anthropic.com/v1", allow_external=True), transport).list_models()
        self.assertEqual([model.id for model in models], ["first", "second"])
        self.assertTrue(models[0].vision)
        self.assertTrue(transport.calls[1][1].endswith("/models?after_id=first"))

    async def test_anthropic_budget_validated_before_generation(self):
        transport = Transport({"data": []})
        provider = Provider(ModelConfig("anthropic", "https://api.anthropic.com/v1", allow_external=True, model="claude"), transport)
        with self.assertRaisesRegex(ValueError, "smaller than"):
            await provider.generate("claude", "Hi", "", [], {"thinking_budget": 1024, "max_tokens": 1024})
        self.assertFalse(transport.calls)

    async def test_lmstudio_discovery_reuses_matching_instance(self):
        models = {"models": [
            {"key": "embed", "type": "embedding"},
            {"key": "vlm", "display_name": "Vision", "type": "llm", "capabilities": {"vision": True},
             "loaded_instances": [{"id": "vlm-2", "config": {"context_length": 8192}}]},
        ]}
        transport = Transport(models)
        provider = Provider(ModelConfig("lmstudio", "http://localhost:1234/api/v1", "vlm", load_options={"context_length": 8192}), transport)
        self.assertEqual(await provider.load(), "vlm-2")
        self.assertEqual(transport.calls[0][1], "http://127.0.0.1:1234/api/v1/models")
        self.assertEqual(len(transport.calls), 1)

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
        self.assertEqual(len(result.warnings), 1)

    async def test_token_exhaustion_and_broken_json_do_not_become_captions(self):
        transport = Transport({"output": [{"type": "reasoning", "content": "private"}],
                               "stats": {"total_output_tokens": 64, "reasoning_output_tokens": 64}})
        provider = Provider(ModelConfig("lmstudio", model="fixture"), transport)
        provider._models["fixture"] = ModelInfo("fixture")
        with self.assertRaisesRegex(ProviderError, "max_tokens .*64"):
            await provider.generate("fixture", "Hi", "", [], {"max_tokens": 64})
        truncated = Transport({"choices": [{"message": {"content": '{"caption":'}}]})
        with self.assertRaisesRegex(ProviderError, "structured output"):
            await Provider(ModelConfig("openai_compatible"), truncated).generate(
                "fixture", "Hi", "", [], {"json_schema": {"type": "object"}})

    async def test_lmstudio_schema_and_seed_keep_native_lifecycle_and_token(self):
        transport = Transport(
            {"models": [{"key": "vlm", "type": "llm", "loaded_instances": []}]},
            {"instance_id": "native-instance"},
            {"model": "vlm", "choices": [{"message": {"content": '{"caption":"cat"}'}}]},
            {"instance_id": "native-instance"},
        )
        provider = Provider(ModelConfig("lmstudio", "http://localhost:1234/proxy", "vlm"), transport)
        provider._models["vlm"] = ModelInfo("vlm", vision=True)
        schema = {"type": "object", "properties": {"caption": {"type": "string"}}, "required": ["caption"], "additionalProperties": False}
        with patch.dict(os.environ, {"LM_API_TOKEN": "native-token", "OPENAI_COMPATIBLE_API_KEY": "wrong-token"}):
            result = await provider.generate("vlm", "Describe", "Be brief", [IMAGE], {"seed": 5, "json_schema": schema})
            await provider.unload(result.model_id)
        self.assertEqual([call[1] for call in transport.calls], [
            "http://127.0.0.1:1234/proxy/api/v1/models",
            "http://127.0.0.1:1234/proxy/api/v1/models/load",
            "http://127.0.0.1:1234/proxy/v1/chat/completions",
            "http://127.0.0.1:1234/proxy/api/v1/models/unload",
        ])
        request = transport.calls[2][2]
        self.assertEqual(request["headers"]["Authorization"], "Bearer native-token")
        body = request["json"]
        self.assertEqual(body["model"], "native-instance")
        self.assertEqual(body["seed"], 5)
        self.assertEqual(body["response_format"]["json_schema"]["schema"], schema)
        self.assertEqual(body["messages"][1]["content"][1]["image_url"]["url"], IMAGE)
        self.assertEqual(result.model_id, "native-instance")
        self.assertEqual(transport.calls[3][2]["json"], {"instance_id": "native-instance"})

    async def test_lmstudio_seed_reuses_managed_instance_without_second_load(self):
        transport = Transport({"choices": [{"message": {"content": "caption"}}]})
        provider = Provider(ModelConfig("lmstudio", model="vlm", lifecycle="managed"), transport)
        provider._models["vlm"] = ModelInfo("vlm")
        provider.last_model_id = "already-loaded"
        with self.assertRaisesRegex(ValueError, "reasoning.*seed"):
            await provider.generate("already-loaded", "Hi", "", [], {"seed": 0, "reasoning": "off", "drop_unsupported": False})
        result = await provider.generate("already-loaded", "Hi", "", [], {
            "seed": 0, "max_tokens": 128, "presence_penalty": -1, "min_p": 0.1, "reasoning": "off",
        })
        self.assertEqual(len(result.warnings), 2)
        self.assertEqual(len(transport.calls), 1)
        self.assertEqual(transport.calls[0][2]["json"]["model"], "already-loaded")
        body = transport.calls[0][2]["json"]
        self.assertFalse(set(body) & {"reasoning_effort", "min_p"})
        self.assertEqual((body["seed"], body["max_tokens"], body["presence_penalty"]), (0, 128, -1))
        self.assertEqual(result.model_id, "already-loaded")

    async def test_lmstudio_hybrid_failure_preserves_acquired_instance(self):
        transport = Transport(
            {"models": [{"key": "vlm", "type": "llm", "loaded_instances": [{"id": "exact-id", "config": {}}]}]},
            {"choices": []},
        )
        provider = Provider(ModelConfig("lmstudio", model="vlm"), transport)
        provider._models["vlm"] = ModelInfo("vlm")
        with self.assertRaisesRegex(ProviderError, "no final text"):
            await provider.generate("vlm", "Hi", "", [], {"seed": 0})
        self.assertEqual(provider.last_model_id, "exact-id")

    async def test_lmstudio_reloads_when_configuration_differs(self):
        transport = Transport(
            {"models": [{"key": "vlm", "type": "llm", "loaded_instances": [{"id": "other", "config": {"context_length": 2048}}]}]},
            {"instance_id": "new"},
        )
        provider = Provider(ModelConfig("lmstudio", model="vlm", load_options={"context_length": 8192}), transport)
        self.assertEqual(await provider.load(), "new")
        self.assertEqual(transport.calls[1][2]["json"], {"model": "vlm", "context_length": 8192})

    async def test_lmstudio_explicit_instance_never_reuses_sibling(self):
        transport = Transport({"models": [{"key": "vlm", "type": "llm", "loaded_instances": [
            {"id": "first", "config": {}}, {"id": "selected", "config": {}},
        ]}]})
        provider = Provider(ModelConfig("lmstudio", model="selected"), transport)
        self.assertEqual(await provider.load(), "selected")

    async def test_empty_native_answer_retains_instance_for_cleanup(self):
        transport = Transport({"model_instance_id": "just-loaded", "output": []})
        provider = Provider(ModelConfig("lmstudio", model="vlm"), transport)
        provider._models["vlm"] = ModelInfo("vlm")
        with self.assertRaises(ProviderError):
            await provider.generate("vlm", "Hello", "", [])
        self.assertEqual(provider.last_model_id, "just-loaded")

    def test_config_urls_have_one_lifecycle_identity(self):
        self.assertEqual(ModelConfig("lmstudio", "http://localhost:1234/api/v1/").base_url,
                         ModelConfig("lmstudio", "http://localhost:1234/v1").base_url)
        self.assertEqual(ModelConfig("ollama", "127.0.0.1/api/").base_url,
                         ModelConfig("ollama", "http://localhost:11434").base_url)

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

    async def test_ollama_managed_runtime_options_survive_each_generation(self):
        transport = Transport({"done": True}, {"message": {"content": "first"}}, {"message": {"content": "second"}})
        options = {"num_ctx": 8192, "num_gpu": 12, "temperature": .5}
        provider = Provider(ModelConfig("ollama", model="local", lifecycle="managed", load_options=options), transport)
        provider._models["local"] = ModelInfo("local")
        await provider.load()
        await provider.generate("local", "one", "", [], {"temperature": .2, "advanced": {"options": {"num_ctx": 4096}}})
        await provider.generate("local", "two", "", [])
        self.assertEqual([call[2]["json"]["options"] for call in transport.calls], [
            options, {"num_ctx": 4096, "num_gpu": 12, "temperature": .2}, options,
        ])
        self.assertEqual(provider.config.load_options, options)

    async def test_ollama_token_usage_and_output_limit_are_reported(self):
        response = {"done": True, "done_reason": "length", "message": {"content": "partial"},
                    "prompt_eval_count": 12, "prompt_eval_cached_count": 4, "eval_count": 24,
                    "eval_duration": 500, "total_duration": 700, "load_duration": None}
        provider = Provider(ModelConfig("ollama", model="local"), Transport(response))
        provider._models["local"] = ModelInfo("local")
        result = await provider.generate("local", "one", "", [])
        self.assertEqual(result.usage, {key: response[key] for key in (
            "prompt_eval_count", "prompt_eval_cached_count", "eval_count", "eval_duration", "total_duration")})
        self.assertIn("token limit", result.warnings[0])

    async def test_ollama_tool_turn_is_not_a_final_caption(self):
        provider = Provider(ModelConfig("ollama", model="local"), Transport({
            "done": True, "message": {"content": "working", "tool_calls": [{"function": {"name": "search"}}]},
        }))
        provider._models["local"] = ModelInfo("local")
        with self.assertRaisesRegex(ProviderError, "tool call"):
            await provider.generate("local", "one", "", [])

    async def test_vision_metadata_prevents_invalid_request(self):
        transport = Transport({"capabilities": ["completion"]})
        provider = Provider(ModelConfig("ollama", model="text-only"), transport)
        with self.assertRaisesRegex(ProviderError, "does not support images"):
            await provider.generate("text-only", "Hi", "", [IMAGE])
        self.assertEqual(len(transport.calls), 1)

    async def test_ollama_known_non_thinking_model_omits_control(self):
        for capabilities in ([], ["completion", "vision"]):
            with self.subTest(capabilities=capabilities):
                transport = Transport({"capabilities": capabilities}, {"message": {"content": "caption"}})
                result = await Provider(ModelConfig("ollama", model="plain"), transport).generate("plain", "Hi", "", [], {"reasoning": "on"})
                self.assertNotIn("think", transport.calls[1][2]["json"])
                self.assertTrue(result.warnings)

    async def test_generic_reasoning_on_uses_default(self):
        transport = Transport({"choices": [{"message": {"content": "caption"}}]})
        await Provider(ModelConfig("openai_compatible", model="local"), transport).generate("local", "Hi", "", [], {"reasoning": "on"})
        self.assertNotIn("reasoning_effort", transport.calls[0][2]["json"])

    async def test_only_leading_embedded_thinking_is_separated(self):
        cases = [
            ("  <think>thought</think>\nCaption", "", "Caption", "thought"),
            ("<think>first</think><think>second</think>Caption", "", "Caption", "first\n\nsecond"),
            ("Caption mentions <think>literal</think> tags", "", "Caption mentions <think>literal</think> tags", ""),
            ("<think>literal</think> Caption", "native", "<think>literal</think> Caption", "native"),
        ]
        for content, native, expected_text, expected_thinking in cases:
            with self.subTest(content=content, native=native):
                transport = Transport({"choices": [{"message": {"content": content, "reasoning_content": native}}]})
                result = await Provider(ModelConfig("openai_compatible", model="local"), transport).generate("local", "Hi", "", [])
                self.assertEqual((result.text, result.thinking), (expected_text, expected_thinking))

    async def test_malformed_outputs_are_actionable_provider_errors(self):
        for name, data in (("openai", {"output": None}),
                           ("openai_compatible", {"choices": [{"message": None}]}),
                           ("openai_compatible", {"choices": []}),
                           ("anthropic", {"content": [{"type": "text", "text": None}]}),
                           ("lmstudio", {"output": "unexpected"}),
                           ("ollama", {"message": []})):
            with self.subTest(provider=name):
                provider = Provider(ModelConfig(name, "http://127.0.0.1", "fixture", "OPENAI_API_KEY"), Transport(data))
                provider._models["fixture"] = ModelInfo("fixture")
                with self.assertRaisesRegex(ProviderError, "no final text"):
                    await provider.generate("fixture", "Hi", "", [])

    async def test_credentials_resolve_at_request_time(self):
        transport = Transport({"data": []})
        provider = Provider(ModelConfig("openai", "https://api.openai.com/v1", api_key_env="CAPTION_TEST_KEY", allow_external=True), transport)
        with patch.dict(os.environ, {"CAPTION_TEST_KEY": "rotated"}):
            await provider.list_models()
        self.assertEqual(transport.calls[0][2]["headers"]["Authorization"], "Bearer rotated")

    async def test_compatible_server_never_inherits_hosted_openai_key(self):
        transport = Transport({"data": []})
        with patch.dict(os.environ, {"OPENAI_COMPATIBLE_API_KEY": ""}):
            await Provider(ModelConfig("openai_compatible"), transport).list_models()
        self.assertNotIn("Authorization", transport.calls[0][2]["headers"])

    async def test_hosted_default_keys_are_restricted_to_official_origin(self):
        for name in ("openai", "anthropic"):
            transport = Transport({"data": []})
            with self.subTest(provider=name), self.assertRaisesRegex(ProviderError, "custom.*endpoint"):
                await Provider(ModelConfig(name, "https://custom.example/v1", allow_external=True), transport).list_models()
            self.assertEqual(transport.calls, [])

    async def test_custom_origin_accepts_explicit_key_environment(self):
        transport = Transport({"data": []})
        with patch.dict(os.environ, {"CUSTOM_PROVIDER_KEY": "custom-secret"}):
            await Provider(ModelConfig("openai", "https://custom.example/v1", allow_external=True, api_key_env="CUSTOM_PROVIDER_KEY"), transport).list_models()
        self.assertEqual(transport.calls[0][2]["headers"]["Authorization"], "Bearer custom-secret")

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

    def test_configuration_validates_before_resource_operations(self):
        for timeout in (0, -1, True, "120", float("nan"), float("inf"), 10 ** 1000):
            with self.subTest(timeout_type=type(timeout).__name__), self.assertRaisesRegex(ValueError, "timeout"):
                ModelConfig("ollama", timeout=timeout)
        for options in ({"num_ctx": float("nan")}, {"other": {1, 2}}, {1: "invalid"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ModelConfig("ollama", load_options=options)
        for options in ({"unknown": 1}, {"flash_attention": "true"}, {"context_length": True}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "LM Studio load option"):
                ModelConfig("lmstudio", load_options=options)
        for url in ("http://localhost:wrong", "http://[invalid", "http://localhost:99999"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "Base URL"):
                ModelConfig("openai_compatible", base_url=url)

    def test_large_integer_parameters_do_not_overflow_finiteness_checks(self):
        large = 10 ** 1000
        self.assertEqual(parse_parameters({"seed": large}), {"seed": large})
        with self.assertRaisesRegex(ValueError, "temperature must be between"):
            parse_parameters({"temperature": large})
        for value in ('{"seed":1,"seed":2}', '{"advanced":{"options":{"num_ctx":4096,"num_ctx":8192}}}'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "duplicate"):
                parse_parameters(value)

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

    async def test_lmstudio_instance_alias_metadata_is_fetched_once_per_batch(self):
        transport = Transport(
            {"models": [{"key": "model-key", "type": "llm", "loaded_instances": [{"id": "instance"}]}]},
            {"model_instance_id": "instance", "output": [{"type": "message", "content": "first"}]},
            {"model_instance_id": "instance", "output": [{"type": "message", "content": "second"}]},
        )
        provider = Provider(ModelConfig("lmstudio", model="instance"), transport)
        await provider.generate("instance", "First", "", [])
        await provider.generate("instance", "Second", "", [])
        self.assertEqual([call[0] for call in transport.calls], ["GET", "POST", "POST"])

    async def test_unavailable_optional_metadata_is_not_retried_for_each_batch_item(self):
        transport = Transport(
            ProviderError("metadata unavailable", status=404),
            {"output": [{"type": "message", "content": "first"}]},
            {"output": [{"type": "message", "content": "second"}]},
        )
        provider = Provider(ModelConfig("lmstudio", model="manual-id"), transport)
        first = await provider.generate("manual-id", "First", "", [])
        second = await provider.generate("manual-id", "Second", "", [])
        self.assertEqual((first.text, second.text), ("first", "second"))
        self.assertEqual([call[0] for call in transport.calls], ["GET", "POST", "POST"])
        self.assertTrue(first.warnings)

    async def test_discovery_ignores_malformed_optional_capabilities_and_model_ids(self):
        fixtures = {
            "lmstudio": {"models": [
                {"key": ["bad"], "type": "llm"}, {"key": "valid", "type": "llm", "capabilities": None},
            ]},
            "anthropic": {"data": [
                {"id": {"bad": "id"}}, {"id": "valid", "capabilities": {"image_input": "unknown"}},
            ]},
            "ollama": {"models": [{"model": ["bad"]}, {"model": None, "name": "valid"}]},
        }
        for name, data in fixtures.items():
            with self.subTest(provider=name):
                models = await Provider(ModelConfig(name, "http://127.0.0.1", api_key_env="OPENAI_API_KEY"), Transport(data)).list_models()
                self.assertEqual([model.id for model in models], ["valid"])
                self.assertIsNone(models[0].vision)

    async def test_malformed_nested_capabilities_do_not_break_explicit_controls(self):
        cases = [
            ("anthropic", {"capabilities": {"thinking": None, "effort": 3}},
             {"content": [{"type": "text", "text": "caption"}]}),
            ("lmstudio", {"capabilities": {"reasoning": "unknown"}},
             {"output": [{"type": "message", "content": "caption"}]}),
            ("ollama", {"thinking": None, "capabilities": None},
             {"message": {"content": "caption"}}),
        ]
        for name, metadata, response in cases:
            with self.subTest(provider=name):
                provider = Provider(ModelConfig(name, "http://127.0.0.1", "fixture", "OPENAI_API_KEY"), Transport(response))
                provider._models["fixture"] = ModelInfo("fixture", metadata=metadata)
                result = await provider.generate("fixture", "Hi", "", [], {"reasoning": "high"})
                self.assertEqual(result.text, "caption")

    async def test_invalid_pagination_is_actionable(self):
        provider = Provider(ModelConfig("anthropic", "https://api.anthropic.com/v1", allow_external=True), Transport({"data": [], "has_more": True, "last_id": ["bad"]}))
        with self.assertRaisesRegex(ProviderError, "pagination"):
            await provider.list_models()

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

    async def test_truncated_embedded_thinking_is_not_used_as_caption(self):
        for content in ("<think>still reasoning", " <think>first</think><think>unfinished"):
            with self.subTest(content=content):
                provider = Provider(ModelConfig("openai_compatible", model="fixture"),
                                    Transport({"choices": [{"message": {"content": content}}]}))
                with self.assertRaisesRegex(ProviderError, "unfinished thinking"):
                    await provider.generate("fixture", "Hi", "", [])

    def test_pasted_secret_is_rejected_as_environment_name_without_echo(self):
        secret = "sk-proj-test-literal-secret"
        with self.assertRaises(ValueError) as error:
            ModelConfig("openai", api_key_env=secret)
        self.assertNotIn(secret, str(error.exception))

    async def test_lmstudio_stop_uses_compatible_endpoint_with_native_instance(self):
        transport = Transport(
            {"models": [{"key": "model-key", "type": "llm", "loaded_instances": [{"id": "instance"}]}]},
            {"choices": [{"message": {"content": "caption"}}]},
        )
        provider = Provider(ModelConfig("lmstudio", model="model-key"), transport)
        provider._models["model-key"] = ModelInfo("model-key")
        result = await provider.generate("model-key", "Hi", "", [], {"stop": ["END"]})
        self.assertEqual(result.model_id, "instance")
        self.assertEqual(transport.calls[-1][1], "http://127.0.0.1:1234/v1/chat/completions")
        self.assertEqual(transport.calls[-1][2]["json"]["stop"], ["END"])
        self.assertEqual(transport.calls[-1][2]["json"]["model"], "instance")

    async def test_invalid_credentials_fail_safely_before_http(self):
        for character, message in (("\n", "newline"), ("\x1f", "control character"),
                                   ("\x7f", "control character"), ("\t", "control character"),
                                   ("\u2603", "ASCII")):
            transport = Transport({"data": []})
            with self.subTest(character=repr(character)), patch.dict(os.environ, {"CAPTION_TEST_KEY": "private" + character + "key"}):
                with self.assertRaisesRegex(ProviderError, message) as caught:
                    await Provider(ModelConfig("openai", "https://api.openai.com/v1", api_key_env="CAPTION_TEST_KEY", allow_external=True), transport).list_models()
                self.assertNotIn("private", str(caught.exception))
                self.assertEqual(transport.calls, [])

    async def test_unfinished_remote_response_marks_completion_uncertain(self):
        for name, response in (
            ("openai", {"status": "in_progress", "output": []}),
            ("ollama", {"done": False, "message": {"content": "partial"}}),
        ):
            with self.subTest(provider=name):
                provider = Provider(ModelConfig(name, "http://127.0.0.1", "fixture", "OPENAI_API_KEY"), Transport(response))
                provider._models["fixture"] = ModelInfo("fixture")
                with self.assertRaises(ProviderError) as error:
                    await provider.generate("fixture", "Hi", "", [])
                self.assertTrue(error.exception.request_may_be_running)

    async def test_real_http_timeout_no_retry_and_safe_uncertain_status(self):
        requests = []
        respond = asyncio.Event()

        async def slow(request):
            requests.append(await request.json())
            await respond.wait()
            return web.json_response({"choices": [{"message": {"content": "fixture"}}]})

        async with http_fixture(slow) as url:
            provider = Provider(ModelConfig("openai_compatible", url, "fixture", timeout=.2))
            try:
                with self.assertRaises(ProviderError) as caught:
                    await provider.generate("fixture", "test", "", [])
            finally:
                respond.set()
            self.assertTrue(caught.exception.request_may_be_running)
            self.assertIn("not replayed", str(caught.exception))
            self.assertEqual(len(requests), 1)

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

    async def test_http_gateway_failures_and_bad_success_bodies_preserve_uncertainty(self):
        for status, body in ((408, "timeout"), (502, "bad gateway"), (503, '{"error":"unavailable"}'),
                             (504, "gateway timeout"), (200, "invalid JSON"), (200, "[]")):
            calls = []

            async def response(request):
                calls.append(request.method)
                return web.Response(status=status, text=body)

            with self.subTest(status=status, body=body):
                async with http_fixture(response) as url:
                    provider = Provider(ModelConfig("openai_compatible", url, "fixture"))
                    with self.assertRaises(ProviderError) as caught:
                        await provider.generate("fixture", "private prompt", "", [])
                    self.assertTrue(caught.exception.request_may_be_running)
                    self.assertEqual(calls, ["POST"])
                    with self.assertRaises(ProviderError) as discovery:
                        await provider.list_models()
                    self.assertFalse(discovery.exception.request_may_be_running)

    async def test_http_strict_json_failures_are_safe_and_mark_post_uncertain(self):
        depth = 20000
        for body in ('{"choices":[],"choices":[]}', '{"usage":{"tokens":NaN}}',
                     '{"usage":{"tokens":1e999}}', '[' * depth + '0' + ']' * depth):
            async def response(request):
                return web.Response(text=body, content_type="application/json")

            with self.subTest(body_kind=body[:20]):
                async with http_fixture(response) as url:
                    provider = Provider(ModelConfig("openai_compatible", url, "fixture"))
                    with self.assertRaisesRegex(ProviderError, "invalid JSON") as caught:
                        await provider.generate("fixture", "private prompt", "", [])
                    self.assertTrue(caught.exception.request_may_be_running)
                    self.assertNotIn("private prompt", str(caught.exception))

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

    async def test_explicit_environment_proxy_and_proxy_credentials_are_preserved(self):
        observed = []

        async def proxy(request):
            observed.append((request.raw_path, request.headers.get("Authorization"),
                             request.headers.get("Proxy-Authorization")))
            return web.json_response({"choices": [{"message": {"content": "proxied caption"}}]})

        async with http_fixture(proxy) as url:
            proxy_url = url.replace("http://", "http://proxy-user:proxy-pass@", 1)
            with patch.dict(os.environ, {"HTTP_PROXY": proxy_url, "http_proxy": proxy_url,
                                         "NO_PROXY": "", "no_proxy": "", "AUTOCAPTION_TEST_KEY": "selected-key"}):
                provider = Provider(ModelConfig("openai_compatible", "http://model.fixture.invalid/v1",
                                                "fixture", "AUTOCAPTION_TEST_KEY", allow_external=True))
                result = await provider.generate("fixture", "hello", "", [])
                self.assertEqual(result.text, "proxied caption")
        self.assertEqual(observed, [("http://model.fixture.invalid/v1/chat/completions", "Bearer selected-key",
                                     "Basic cHJveHktdXNlcjpwcm94eS1wYXNz")])

    async def test_malformed_display_names_fall_back_to_ids_without_exposing_objects(self):
        for name, data in (
            ("lmstudio", {"models": [{"key": "model", "type": "llm", "display_name": {"private": "metadata"}}]}),
            ("ollama", {"models": [{"model": "model", "name": ["private", "metadata"]}]}),
            ("anthropic", {"data": [{"id": "model", "display_name": {"private": "metadata"}}]}),
        ):
            with self.subTest(provider=name):
                models = await Provider(ModelConfig(name, "http://127.0.0.1", api_key_env="OPENAI_API_KEY"), Transport(data)).list_models()
                self.assertEqual([(model.id, model.name) for model in models], [("model", "model")])

    async def test_completed_ollama_generation_error_retains_exact_cleanup_target(self):
        provider = Provider(ModelConfig("ollama", model="fixture"), Transport(ProviderError("completed rejection", 400)))
        provider._models["fixture"] = ModelInfo("fixture")
        with self.assertRaises(ProviderError):
            await provider.generate("fixture", "hello", "", [])
        self.assertEqual(provider.last_model_id, "fixture")


if __name__ == "__main__":
    unittest.main()
