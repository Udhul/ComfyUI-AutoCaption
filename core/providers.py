"""Small REST adapters for text/vision models; no provider SDK or local inference."""

from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from .json_utils import parse_json
from .http import NetworkPolicyError, bearer_headers, check_destination, environment_proxy, local_host


LOCAL_DEFAULTS = {
    "lmstudio": "http://127.0.0.1:1234",
    "openai_compatible": "http://127.0.0.1:1234/v1",
    "ollama": "http://127.0.0.1:11434",
}
OFFICIAL_HOSTS = {"openai": "api.openai.com", "anthropic": "api.anthropic.com"}
DEFAULT_KEY_ENVS = {
    "lmstudio": "LM_API_TOKEN", "openai": "OPENAI_API_KEY",
    "openai_compatible": "OPENAI_COMPATIBLE_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY", "ollama": "OLLAMA_API_KEY",
}
ANTHROPIC_VERSION = "2026-10-21"
RESERVED_FIELDS = {
    "model", "model_id", "input", "messages", "prompt", "system", "system_prompt",
    "instructions", "stream", "stream_options", "store", "previous_response_id",
    "conversation", "background", "api_key", "headers", "base_url", "url",
    "authorization", "tools", "tool_choice", "integrations", "keep_alive",
}
SAMPLING = {
    "temperature": (0, 2), "top_p": (0, 1), "min_p": (0, 1), "top_k": (0, None),
    "repeat_penalty": (0, None), "presence_penalty": (-2, 2), "frequency_penalty": (-2, 2),
    "seed": (0, None),
}
COMMON_FIELDS = {
    *SAMPLING, "prompt_template", "max_tokens", "max_output_tokens",
    "reasoning", "thinking_budget", "json_schema", "advanced", "stop", "drop_unsupported",
}
REASONING = ["default", "off", "on", "none", "minimal", "low", "medium", "high", "xhigh", "max"]
LMSTUDIO_LOAD_OPTIONS = {"context_length", "eval_batch_size", "num_experts",
                        "flash_attention", "offload_kv_cache_to_gpu"}


def normalize_base_url(provider: str, value: str) -> str:
    """Canonicalize documented API suffixes so lifecycle locks share one endpoint."""
    if not isinstance(value, str):
        raise ValueError("Base URL must be an HTTP(S) endpoint.")
    base_url = value.strip() or LOCAL_DEFAULTS.get(provider)
    if not base_url:
        raise NetworkPolicyError("Enter an explicit server URL for this provider. No public server is selected by default.")
    base_url = base_url.rstrip("/")
    local = re.fullmatch(r"(localhost|127\.0\.0\.1|\[::1\])(?::([0-9]+))?(/.*)?", base_url, re.I)
    if local and provider in LOCAL_DEFAULTS:
        host, port, path = local.groups()
        port = port or urlsplit(LOCAL_DEFAULTS[provider]).port
        base_url = f"http://{host}:{port}{path or ''}"
    try:
        parsed = urlsplit(base_url)
        parsed.port
    except ValueError:
        raise ValueError("Base URL must contain a valid hostname and port.") from None
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Base URL must be an HTTP(S) endpoint without credentials, query, or fragment.")
    if provider == "lmstudio":
        for suffix in ("/api/v1", "/api/v0", "/v1"):
            if base_url.endswith(suffix):
                return base_url[:-len(suffix)]
    elif provider == "ollama" and base_url.endswith("/api"):
        return base_url[:-4]
    elif provider in {"openai", "openai_compatible", "anthropic"} and not parsed.path.rstrip("/"):
        return base_url + "/v1"
    return base_url


@dataclass(frozen=True)
class ModelConfig:
    """Reusable endpoint/model selection; credentials remain in server environment."""

    provider: str
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    timeout: float = 120
    lifecycle: str = "server_default"
    load_options: dict[str, Any] = field(default_factory=dict)
    allow_external: bool = False

    def __post_init__(self):
        if self.provider not in DEFAULT_KEY_ENVS:
            raise ValueError(f"Unknown provider: {self.provider}.")
        if self.lifecycle not in {"server_default", "managed"}:
            raise ValueError("Lifecycle must be server_default or managed.")
        if not isinstance(self.load_options, dict):
            raise ValueError("Load options must be a JSON object.")
        if not all(isinstance(key, str) for key in self.load_options):
            raise ValueError("Load option names must be strings.")
        try:
            options = parse_json(json.dumps(self.load_options, allow_nan=False))
        except (TypeError, ValueError, RecursionError):
            raise ValueError("Load options must contain finite JSON values.") from None
        if self.provider == "lmstudio":
            unknown = set(options) - LMSTUDIO_LOAD_OPTIONS
            if unknown:
                raise ValueError(f"Unsupported LM Studio load options: {', '.join(sorted(unknown))}.")
            for name, value in options.items():
                boolean = name in {"flash_attention", "offload_kv_cache_to_gpu"}
                if (boolean and not isinstance(value, bool)) or (not boolean and type(value) not in (int, float)):
                    raise ValueError(f"LM Studio load option {name} must be {'a boolean' if boolean else 'a number'}.")
        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)):
            raise ValueError("Request timeout must be a positive finite number.")
        try:
            valid_timeout = self.timeout > 0 and math.isfinite(self.timeout)
        except OverflowError:
            valid_timeout = False
        if not valid_timeout:
            raise ValueError("Request timeout must be a positive finite number.")
        if not isinstance(self.model, str):
            raise ValueError("Model ID must be text.")
        if not isinstance(self.api_key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}|", self.api_key_env):
            raise ValueError("API key setting must name an environment variable, not contain a secret.")
        url = normalize_base_url(self.provider, self.base_url)
        url = check_destination(url, self.allow_external)
        object.__setattr__(self, "base_url", url)
        object.__setattr__(self, "model", self.model.strip())
        object.__setattr__(self, "load_options", options)


@dataclass(frozen=True)
class ModelInfo:
    """A selectable model and authoritative capabilities when the API exposes them."""

    id: str
    name: str = ""
    vision: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def reasoning_options(self):
        caps = _mapping(self.metadata.get("capabilities"))
        allowed = _mapping(caps.get("reasoning")).get("allowed_options")
        if isinstance(allowed, list):
            return [item for item in allowed if item in REASONING]
        if "reasoning" not in caps and isinstance(self.metadata.get("capabilities"), dict):
            return []
        return None


@dataclass
class Generation:
    """Final text, separately reported thinking, usage, and compatibility notices."""

    text: str
    thinking: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    model_id: str = ""


class ProviderError(RuntimeError):
    """A safe, actionable provider failure with an optional HTTP status."""

    def __init__(self, message: str, status: int | None = None, request_may_be_running: bool = False,
                 unsupported_parameter: str | None = None):
        super().__init__(message)
        self.status = status
        self.request_may_be_running = request_may_be_running
        self.unsupported_parameter = unsupported_parameter


def _items(value) -> list[dict]:
    """Ignore unknown/malformed output blocks without treating them as final text."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _mapping(value) -> dict:
    """Missing or malformed optional metadata means capability is unknown."""
    return value if isinstance(value, dict) else {}


def _capability(value) -> bool | None:
    return value if isinstance(value, bool) else None


def _model_name(value, fallback):
    """Optional display metadata must not leak an arbitrary nested server object."""
    return value if isinstance(value, str) and value else fallback


def _text_blocks(value, block_type: str, field_name: str) -> str:
    return "".join(item[field_name] for item in _items(value)
                   if item.get("type") == block_type and isinstance(item.get(field_name), str))


def parse_parameters(value: dict | str | None, **overrides) -> dict:
    """Validate optional generation settings before any network or memory operation."""
    if value in (None, ""):
        value = {}
    if isinstance(value, str):
        try:
            value = parse_json(value)
        except ValueError as exc:
            raise ValueError(f"Generation parameters must be valid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise ValueError("Generation parameters must be a JSON object.")
    if not all(isinstance(key, str) for key in value):
        raise ValueError("Generation parameter names must be strings.")
    result = {key: item for key, item in value.items() if item is not None}
    result.update(overrides)
    unknown = set(result) - COMMON_FIELDS
    if unknown:
        raise ValueError(f"Unknown generation settings: {', '.join(sorted(unknown))}. Put provider-specific fields inside advanced.")
    advanced = result.get("advanced", {})
    if not isinstance(advanced, dict):
        raise ValueError("advanced must be a JSON object.")
    # Pasted common controls still need the same validation and API translation.
    common = advanced.keys() & {*SAMPLING, "max_tokens", "max_output_tokens", "thinking_budget"}
    if isinstance(advanced.get("reasoning"), str):
        common.add("reasoning")
    if common:
        advanced = result["advanced"] = advanced.copy()
        for key in common:
            if key in result:
                raise ValueError(f"Set {key} only once. Remove the duplicate from advanced.")
            result[key] = advanced.pop(key)
    for key, limits in {**SAMPLING, "max_tokens": (1, None), "max_output_tokens": (1, None),
                        "thinking_budget": (1, None)}.items():
        if key not in result:
            continue
        item = result[key]
        if isinstance(item, bool) or not isinstance(item, (int, float)) or (isinstance(item, float) and not math.isfinite(item)):
            raise ValueError(f"{key} must be a finite number.")
        if item < limits[0] or (limits[1] is not None and item > limits[1]):
            raise ValueError(f"{key} must be between {limits[0]} and {limits[1] or 'the provider limit'}.")
        if key in {"seed", "top_k", "max_tokens", "max_output_tokens", "thinking_budget"} and not isinstance(item, int):
            raise ValueError(f"{key} must be an integer.")
    if "max_tokens" in result and "max_output_tokens" in result:
        raise ValueError("Use only one of max_tokens and max_output_tokens.")
    if "prompt_template" in result:
        template = result["prompt_template"]
        if not isinstance(template, str) or "{prompt}" not in template:
            raise ValueError("Include {prompt} in the prompt template so the input is preserved.")
    if "json_schema" in result:
        schema = result["json_schema"]
        if not isinstance(schema, dict) or not schema or "json_schema" in schema or "response_format" in schema:
            raise ValueError("Paste the JSON Schema itself, without a response_format or json_schema wrapper.")
        if "properties" in schema and not isinstance(schema["properties"], dict):
            raise ValueError("JSON Schema properties must be an object mapping field names to schemas.")
    if not isinstance(result.get("drop_unsupported", True), bool):
        raise ValueError("drop_unsupported must be true or false.")
    if result.get("reasoning", "default") not in REASONING:
        raise ValueError("Unknown reasoning mode. Choose default, off, on or a supported effort level.")
    if "stop" in result and not (isinstance(result["stop"], str) or
                                  isinstance(result["stop"], list) and all(isinstance(s, str) for s in result["stop"])):
        raise ValueError("stop must be a string or list of strings.")
    forbidden = {str(key) for key in advanced if str(key).lower() in RESERVED_FIELDS}
    if forbidden:
        raise ValueError(f"advanced cannot override request routing or content: {', '.join(sorted(forbidden))}.")
    if "options" in advanced and not isinstance(advanced["options"], dict):
        raise ValueError("advanced.options must be a JSON object.")
    if "advanced" in advanced:
        raise ValueError("Paste only the extra request fields in provider JSON, without an advanced wrapper.")
    fields = advanced.keys() | advanced.get("options", {}).keys()
    conflicts = fields.intersection(result)
    for aliases in ({"max_tokens", "max_output_tokens", "num_predict", "max_completion_tokens"},
                    {"json_schema", "format", "response_format"}, {"reasoning", "reasoning_effort", "think", "thinking"}):
        if aliases.intersection(result):
            conflicts.update(aliases.intersection(fields))
    for key in ("text", "output_config"):
        if key in advanced and "json_schema" in result and (
                not isinstance(advanced[key], dict) or "format" in advanced[key]):
            conflicts.add(key)
    if "reasoning" in result and "effort" in _mapping(advanced.get("output_config")):
        conflicts.add("output_config.effort")
    if conflicts:
        raise ValueError(f"Set {', '.join(sorted(conflicts))} only once. Remove the duplicate from advanced.")
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise ValueError("Generation parameters must contain finite JSON values.") from None
    return result


def generation_route(provider, params):
    """Resolve incompatible endpoint requirements before releasing or loading models."""
    reasoning = params.get("reasoning", "default")
    if provider == "anthropic" and "thinking_budget" in params:
        budget = params["thinking_budget"]
        if reasoning not in ("default", "on"):
            raise ValueError("Choose default or on for manual reasoning, or set Max reasoning tokens to 0 to use effort.")
        if budget < 1024 or budget >= params.get("max_tokens", params.get("max_output_tokens", 4096)):
            raise ValueError("Anthropic thinking_budget must be at least 1024 and smaller than max_tokens (default 4096).")
    if provider != "lmstudio":
        return provider
    advanced = params.get("advanced", {})
    fields = params.keys() | advanced.keys()
    compatible = fields & {"json_schema", "response_format", "stop", "seed", "presence_penalty", "frequency_penalty", "logit_bias"}
    native = fields & {"min_p", "context_length"}
    if reasoning != "default" or "reasoning" in advanced:
        native.add("reasoning")
    if compatible and native and (not params.get("drop_unsupported", True) or native.intersection(advanced)):
        raise ValueError(f"LM Studio cannot combine {', '.join(sorted(native))} with {', '.join(sorted(compatible))}. "
                         "Clear one group of settings. Use seed -1 (fixed) for native reasoning.")
    if compatible:
        return "openai_compatible"
    if params.get("temperature", 0) > 1 and not params.get("drop_unsupported", True):
        raise ValueError("LM Studio native temperature must be between 0 and 1.")
    return "lmstudio"


class Provider:
    """REST serialization and discovery; the model handle owns lifecycle ordering."""

    def __init__(self, config: ModelConfig, transport=None):
        self.config = config
        self.provider = config.provider
        self.base_url = config.base_url
        self.transport = transport
        self._models: dict[str, ModelInfo] = {}
        self.last_model_id: str | None = None

    def _headers(self) -> dict[str, str]:
        target = urlsplit(self.base_url)
        if not self.config.api_key_env:
            if self.provider in OFFICIAL_HOSTS:
                if target.scheme != "https" or target.hostname != OFFICIAL_HOSTS[self.provider] or target.port not in (None, 443):
                    raise ProviderError(f"For a custom {self.provider} endpoint, set api_key_env to the environment variable intended for that server. The default hosted API key is not sent to another origin.")
            elif not local_host(target.hostname):
                return {"Content-Type": "application/json"}
        env = self.config.api_key_env or DEFAULT_KEY_ENVS[self.provider]
        try:
            headers = {"Content-Type": "application/json", **bearer_headers(env)}
        except ValueError as exc:
            raise ProviderError(str(exc)) from None
        if "Authorization" not in headers and self.provider in {"openai", "anthropic"}:
            raise ProviderError(f"Set {env} in the ComfyUI server environment to authenticate {self.provider}.")
        if self.provider == "anthropic":
            headers["anthropic-version"] = ANTHROPIC_VERSION
        return headers

    def _error(self, status: int, data: Any, method="GET") -> ProviderError:
        """Use safe protocol diagnostics, never server messages that may echo inputs."""
        error = data.get("error", data) if isinstance(data, dict) else {}
        advice = {
            400: "Check model capabilities and generation parameters.",
            401: "Check the API key environment variable and server authentication.",
            403: "Check API key permissions and model access.",
            404: "Check the base URL and model ID; LM Studio native REST requires 0.4.0 or newer.",
            408: "The server timed out; check server availability and request limits.",
            413: "The request is too large; reduce the number or size of images or prompt length.",
            422: "Check model capabilities and generation parameter types/ranges.",
            429: "The provider is rate limited or out of quota; retry later.",
        }.get(status, "Check the provider server logs and availability.")
        code = error.get("code") or error.get("type") if isinstance(error, dict) else None
        # Only recognized codes influence diagnostics; even arbitrary code/param
        # fields from a proxy can contain private request content.
        if isinstance(code, str):
            advice = {
                "context_length_exceeded": "The model's context limit was exceeded; shorten prompts, reduce images/output tokens, or increase supported context length.",
                "insufficient_quota": "The provider account has insufficient quota; check its billing and usage limits.",
                "model_not_found": "Check the model ID and your account's access to that model.",
                "invalid_api_key": "Check the API key environment variable and server authentication.",
                "unsupported_parameter": "A generation parameter is unsupported by this model; remove optional overrides or check its documented capabilities.",
            }.get(code, advice)
        uncertain = method == "POST" and (status == 408 or status >= 500)
        if uncertain:
            advice += " Server completion is unknown; the request was not replayed."
        param = error.get("param") if isinstance(error, dict) else None
        rejected = None
        if status in (400, 422) and isinstance(param, str) and param in COMMON_FIELDS | {"response_format", "reasoning_effort"}:
            advice = f"Check the {param} setting. " + advice
            if code in ("unsupported_parameter", "unsupported_value"):
                rejected = param
        return ProviderError(f"{self.provider} HTTP {status}: {advice}", status, uncertain, rejected)

    async def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        url = check_destination(self.base_url + path, self.config.allow_external)
        headers = self._headers()
        if self.transport is not None:
            return await self.transport(method, url, headers=headers, json=payload, timeout=self.config.timeout)
        timeout = aiohttp.ClientTimeout(total=self.config.timeout, connect=min(self.config.timeout, 10))
        try:
            proxy = environment_proxy(url)
            async with aiohttp.ClientSession(timeout=timeout, trust_env=False) as session:
                async with session.request(method, url, headers=headers, json=payload, proxy=proxy,
                                           allow_redirects=False) as response:
                    try:
                        data = await response.json(content_type=None, loads=parse_json)
                    except (ValueError, UnicodeDecodeError):
                        if response.status >= 300:
                            raise self._error(response.status, {}, method) from None
                        raise ProviderError(f"{self.provider} returned invalid JSON. Check the API base URL.", request_may_be_running=method == "POST") from None
                    if response.status >= 300:
                        raise self._error(response.status, data, method)
                    if not isinstance(data, dict):
                        raise ProviderError(f"{self.provider} returned an unexpected response shape.", request_may_be_running=method == "POST")
                    return data
        except (TimeoutError, asyncio.TimeoutError):
            raise ProviderError(f"{self.provider} request timed out after {self.config.timeout:g}s. Increase timeout or check the server; the request was not replayed.", request_may_be_running=method == "POST") from None
        except aiohttp.ClientError:
            raise ProviderError(f"Cannot reach {self.provider}. Check the base URL, server, and TLS configuration.", request_may_be_running=method == "POST") from None

    async def list_models(self) -> list[ModelInfo]:
        """List available models without loading them or generating tokens."""
        if self.provider == "lmstudio":
            data = await self._request("GET", "/api/v1/models")
            models = [ModelInfo(item["key"], _model_name(item.get("display_name"), item["key"]),
                                _capability(_mapping(item.get("capabilities")).get("vision")), item)
                      for item in _items(data.get("models"))
                      if isinstance(item.get("key"), str) and item["key"] and item.get("type") == "llm"]
        elif self.provider == "ollama":
            data = await self._request("GET", "/api/tags")
            models = [ModelInfo(item.get("model") or item.get("name"),
                                _model_name(item.get("name"), item.get("model")), metadata=item)
                      for item in _items(data.get("models"))
                      if isinstance(item.get("model") or item.get("name"), str) and (item.get("model") or item.get("name"))]
        else:
            models = []
            path = "/models"
            seen_cursors = set()
            while True:
                data = await self._request("GET", path)
                for item in _items(data.get("data")):
                    if not isinstance(item.get("id"), str) or not item["id"] or item.get("lifecycle") == "retired":
                        continue
                    caps = _mapping(item.get("capabilities"))
                    vision = _capability(_mapping(caps.get("image_input")).get("supported"))
                    models.append(ModelInfo(item["id"], _model_name(item.get("display_name"), item["id"]), vision, item))
                if self.provider != "anthropic" or not data.get("has_more"):
                    break
                cursor = data.get("last_id")
                if not isinstance(cursor, str) or not cursor or cursor in seen_cursors:
                    raise ProviderError("Anthropic returned invalid model pagination.")
                seen_cursors.add(cursor)
                from urllib.parse import quote
                path = "/models?after_id=" + quote(cursor, safe="")
        self._models = {item.id: item for item in models}
        return models

    async def model_info(self) -> ModelInfo:
        """Resolve selected model metadata, including native Ollama capabilities."""
        if self.provider == "ollama":
            data = await self._request("POST", "/api/show", {"model": self.config.model})
            caps = data.get("capabilities")
            info = ModelInfo(self.config.model, self.config.model, "vision" in caps if isinstance(caps, list) else None, data)
            self._models[info.id] = info
            return info
        if self.config.model not in self._models:
            await self.list_models()
        if self.config.model in self._models:
            return self._models[self.config.model]
        if self.provider == "lmstudio":
            for info in self._models.values():
                if any(item.get("id") == self.config.model for item in _items(info.metadata.get("loaded_instances"))):
                    self._models[self.config.model] = info
                    return info
        info = ModelInfo(self.config.model, self.config.model)
        self._models[self.config.model] = info
        return info

    async def load(self) -> str:
        """Explicitly load a local-service model; hosted APIs need no loading."""
        options = self.config.load_options or {}
        if self.provider == "lmstudio":
            for info in await self.list_models():
                instances = [item for item in _items(info.metadata.get("loaded_instances"))
                             if isinstance(item.get("id"), str) and item["id"]]
                if info.id != self.config.model and not any(item.get("id") == self.config.model for item in instances):
                    continue
                for instance in instances:
                    if info.id != self.config.model and instance.get("id") != self.config.model:
                        continue
                    if all(_mapping(instance.get("config")).get(key) == value for key, value in options.items()):
                        self.last_model_id = instance["id"]
                        return instance["id"]
                if info.id != self.config.model:
                    raise ValueError("The selected LM Studio instance has different load settings. Select the model key to load a new configuration.")
            data = await self._request("POST", "/api/v1/models/load", {"model": self.config.model, **options})
            if not isinstance(data.get("instance_id"), str) or not data["instance_id"]:
                raise ProviderError("LM Studio load response omitted instance_id.")
            self.last_model_id = data["instance_id"]
            return data["instance_id"]
        if self.provider == "ollama":
            await self._request("POST", "/api/chat", {"model": self.config.model, "messages": [], "stream": False, "options": options})
        return self.config.model

    async def unload(self, instance_id: str) -> None:
        """Unload exactly the selected instance; never unload unrelated models."""
        if self.provider == "lmstudio":
            await self._request("POST", "/api/v1/models/unload", {"instance_id": instance_id})
        elif self.provider == "ollama":
            await self._request("POST", "/api/chat", {"model": instance_id, "messages": [], "stream": False, "keep_alive": 0})

    async def generate(self, model_id: str, prompt: str, system_prompt: str,
                       images: list[str], parameters: dict | None = None) -> Generation:
        """Make one generation request; cancellation closes the HTTP connection."""
        params = parse_parameters(parameters)
        wire_provider = generation_route(self.provider, params)
        notices = []
        info = self._models.get(self.config.model)
        if info is None and self.provider in {"lmstudio", "anthropic", "ollama"}:
            try:
                info = await self.model_info()
            except ProviderError:
                info = ModelInfo(self.config.model, self.config.model)
                self._models[self.config.model] = info
                notices.append("Model metadata is unavailable; provider defaults remain in effect for unspecified controls.")
        if info and info.vision is False and images:
            raise ProviderError("The selected model does not support images. Select a vision model or remove the image input.")
        path, body = self._build_request(wire_provider, model_id, prompt, system_prompt, images, params, info, notices)
        if self.provider == "lmstudio" and wire_provider == "openai_compatible":
            # Chat Completions does not return the native ID needed for exact cleanup.
            if not self.last_model_id or model_id != self.last_model_id:
                model_id = await self.load()
                body["model"] = model_id
        if self.provider == "ollama":
            # Unlike LM Studio, Ollama's selected model ID is already the exact
            # unload target, including when a completed generation returns an error.
            self.last_model_id = model_id
        try:
            data = await self._request("POST", path, body)
        except ProviderError as exc:
            # Only a named validation rejection permits a single corrected request.
            key = exc.unsupported_parameter
            if not key or key not in body or not params.get("drop_unsupported", True):
                raise
            if key == "max_tokens" and self.provider == "openai_compatible" and "max_completion_tokens" not in body:
                body["max_completion_tokens"] = body.pop(key)
                notices.append("Server rejected max_tokens. Applied the same limit as max_completion_tokens.")
            elif key in SAMPLING or key in ("reasoning", "reasoning_effort"):
                del body[key]
                notices.append(f"Server rejected {key}. Used the model default.")
            else:
                raise
            data = await self._request("POST", path, body)
        # Even an empty/refused answer can have loaded a model that needs cleanup.
        if self.provider == "lmstudio":
            returned_instance = data.get("model_instance_id")
            if isinstance(returned_instance, str) and returned_instance:
                self.last_model_id = returned_instance
        else:
            self.last_model_id = model_id
        if data.get("error"):
            raise self._error(400, data)
        return self._read_response(wire_provider, data, notices, params)

    def _build_request(self, wire_provider, model_id, prompt, system_prompt, images, params, info, notices):
        raw_caps = info.metadata.get("capabilities") if info else None
        caps = _mapping(raw_caps)
        reasoning = params.get("reasoning", "default")
        if self.provider == "anthropic" and "thinking_budget" in params and reasoning == "default":
            reasoning = "on"
        advanced = dict(params.get("advanced", {}))
        tokens = params.get("max_tokens", params.get("max_output_tokens"))
        sampling = {key: params[key] for key in SAMPLING if key in params}
        schema = params.get("json_schema")

        def unsupported(message):
            if not params.get("drop_unsupported", True):
                raise ValueError("Unsupported setting. " + message.removeprefix("Ignored "))
            notices.append(message)

        if "thinking_budget" in params and self.provider != "anthropic":
            unsupported("This API has no separate thinking_budget. Use the reasoning selector.")

        def omit(keys, reason):
            removed = [key for key in keys if key in sampling or key in advanced]
            for key in keys:
                sampling.pop(key, None)
                advanced.pop(key, None)
            if removed:
                unsupported(f"Ignored {', '.join(removed)}: {reason}.")

        if self.provider == "lmstudio" and wire_provider == "openai_compatible":
            omit(("min_p",), "LM Studio requires native chat for min P")
            if reasoning != "default":
                unsupported("Ignored reasoning. LM Studio needs Chat Completions for seed, schema, stop or presence/frequency penalties. Use seed -1 and clear these settings for native reasoning.")
                reasoning = "default"

        if wire_provider == "openai":
            if reasoning == "on":
                reasoning = "default"
            if reasoning in {"off", "none"} and re.match(r"^(o[134](?:-|$)|gpt-6-astra|gpt-6\.1-sol)", self.config.model):
                unsupported("This model requires reasoning. Using its default effort.")
                reasoning = "default"
            omit(("top_k", "seed", "min_p", "repeat_penalty", "presence_penalty", "frequency_penalty"), "the OpenAI Responses API does not support these controls")
            if re.match(r"^(o[134](?:-|$)|gpt-[56](?:[.-]|$))", self.config.model) and reasoning not in {"none", "off"}:
                omit(("temperature", "top_p"), "reasoning models use their own sampling defaults")
            content = [{"type": "input_text", "text": prompt}] if prompt else []
            content += [{"type": "input_image", "image_url": image} for image in images]
            body = {"model": model_id, "input": [{"role": "user", "content": content}], "store": False, **sampling}
            if system_prompt:
                body["instructions"] = system_prompt
            if tokens is not None:
                body["max_output_tokens"] = tokens
            if reasoning != "default":
                body["reasoning"] = {"effort": "none" if reasoning == "off" else reasoning}
            if schema is not None:
                body["text"] = {"format": {"type": "json_schema", "name": "caption", "schema": schema, "strict": True}}
            if "stop" in params:
                unsupported("Ignored stop: OpenAI Responses does not expose stop sequences.")
            path = "/responses"
        elif wire_provider == "anthropic":
            omit(SAMPLING, f"Anthropic API {ANTHROPIC_VERSION} does not support sampling controls")
            content = [{"type": "text", "text": prompt}] if prompt else []
            for image in images:
                header, data = image.split(",", 1)
                content.append({"type": "image", "source": {"type": "base64", "media_type": header[5:].split(";")[0], "data": data}})
            body = {"model": model_id, "messages": [{"role": "user", "content": content}], "max_tokens": tokens or 4096}
            if system_prompt:
                body["system"] = system_prompt
            if reasoning != "default":
                types = _mapping(_mapping(caps.get("thinking")).get("types"))
                if reasoning in {"off", "none"}:
                    body["thinking"] = {"type": "disabled"}
                elif params.get("thinking_budget"):
                    budget = params["thinking_budget"]
                    body["thinking"] = {"type": "enabled", "budget_tokens": budget}
                else:
                    body["thinking"] = {"type": "adaptive"}
                    if reasoning not in {"on", "adaptive"}:
                        effort = _mapping(caps.get("effort"))
                        if _mapping(effort.get(reasoning)).get("supported") is False:
                            unsupported(f"Ignored reasoning effort {reasoning}: the model does not support it.")
                        else:
                            body["output_config"] = {"effort": reasoning}
                selected = body["thinking"]["type"]
                if _mapping(types.get(selected)).get("supported") is False:
                    body.pop("thinking")
                    body.pop("output_config", None)
                    unsupported(f"Ignored thinking mode {selected}: the model does not support it.")
            if schema is not None:
                body.setdefault("output_config", {})["format"] = {"type": "json_schema", "schema": schema}
            if "stop" in params:
                body["stop_sequences"] = [params["stop"]] if isinstance(params["stop"], str) else params["stop"]
            path = "/messages"
        elif wire_provider == "lmstudio":
            if sampling.get("temperature", 0) > 1:
                omit(("temperature",), "LM Studio native chat accepts 0 to 1")
            content = [{"type": "text", "content": prompt}] if prompt else []
            content += [{"type": "image", "data_url": image} for image in images]
            body = {"model": model_id, "input": content, "store": False, **sampling}
            if system_prompt:
                body["system_prompt"] = system_prompt
            if tokens is not None:
                body["max_output_tokens"] = tokens
            if reasoning != "default":
                selected = "off" if reasoning == "none" else reasoning
                allowed = info.reasoning_options
                if allowed is None:
                    allowed = ["off", "on", "low", "medium", "high"]
                if selected not in allowed:
                    choices = ", ".join(["default", *allowed])
                    unsupported(f"LM Studio does not support reasoning '{reasoning}' on this model. Available choices are {choices}.")
                else:
                    body["reasoning"] = selected
            path = "/api/v1/chat"
        else:
            messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
            if wire_provider == "ollama":
                content = {"role": "user", "content": prompt}
                if images:
                    content["images"] = [image.split(",", 1)[1] for image in images]
                messages.append(content)
                # Ollama resolves runtime options afresh for every request. Keep
                # managed context/device settings rather than reverting after load.
                options = dict(self.config.load_options) if self.config.lifecycle == "managed" else {}
                body = {"model": model_id, "messages": messages, "stream": False, "options": {**options, **sampling}}
                if tokens is not None:
                    body["options"]["num_predict"] = tokens
                if "stop" in params:
                    body["options"]["stop"] = [params["stop"]] if isinstance(params["stop"], str) else params["stop"]
                if reasoning != "default":
                    selected = {"on": True, "off": False, "none": False}.get(reasoning, reasoning)
                    allowed = _mapping(info.metadata.get("thinking")).get("values") if info else None
                    lacks_thinking = isinstance(raw_caps, list) and "thinking" not in raw_caps
                    if lacks_thinking or (isinstance(allowed, list) and selected not in allowed):
                        unsupported(f"Ignored reasoning {reasoning}: it is not supported by this Ollama model.")
                    else:
                        body["think"] = selected
                if schema is not None:
                    body["format"] = schema
                path = "/api/chat"
            else:
                content = [{"type": "text", "text": prompt}] if prompt else []
                content += [{"type": "image_url", "image_url": {"url": image}} for image in images]
                messages.append({"role": "user", "content": content if images else prompt})
                body = {"model": model_id, "messages": messages, "stream": False, **sampling}
                if tokens is not None:
                    body["max_tokens"] = tokens
                if reasoning not in {"default", "on"}:
                    body["reasoning_effort"] = "none" if reasoning == "off" else reasoning
                if schema is not None:
                    body["response_format"] = {"type": "json_schema", "json_schema": {"name": "caption", "schema": schema, "strict": True}}
                if "stop" in params:
                    body["stop"] = params["stop"]
                path = "/v1/chat/completions" if self.provider == "lmstudio" else "/chat/completions"
        for key, value in advanced.items():
            if isinstance(value, dict) and isinstance(body.get(key), dict):
                body[key] = {**body[key], **value}
            else:
                body[key] = value
        return path, body

    def _read_response(self, wire_provider, data, notices, params):
        thinking = ""
        if wire_provider == "openai":
            if data.get("status") in ("failed", "cancelled", "queued", "in_progress"):
                raise ProviderError(f"OpenAI response did not complete ({data['status']}); the request was not replayed.",
                                    request_may_be_running=data["status"] in ("queued", "in_progress"))
            if any(part.get("type") == "refusal" for item in _items(data.get("output"))
                   for part in _items(item.get("content"))):
                raise ProviderError("OpenAI declined this request; no caption was produced.")
            text = "".join(_text_blocks(item.get("content"), "output_text", "text")
                           for item in _items(data.get("output")) if item.get("type") == "message")
            thinking = "".join(_text_blocks(item.get("summary"), "summary_text", "text")
                               for item in _items(data.get("output")) if item.get("type") == "reasoning")
            if data.get("status") == "incomplete":
                notices.append("The provider returned an incomplete response; increase max_tokens if the output is truncated.")
        elif wire_provider == "anthropic":
            if data.get("stop_reason") == "refusal":
                raise ProviderError("Anthropic declined this request; no caption was produced.")
            if data.get("stop_reason") in ("tool_use", "pause_turn"):
                raise ProviderError("Anthropic returned an unfinished tool turn, not a final caption. Tool execution is not supported.")
            text = _text_blocks(data.get("content"), "text", "text")
            thinking = _text_blocks(data.get("content"), "thinking", "thinking")
            if data.get("stop_reason") in ("max_tokens", "model_context_window_exceeded"):
                notices.append("The response reached a token or context limit and may be truncated.")
        elif wire_provider == "lmstudio":
            text = _text_blocks(data.get("output"), "message", "content")
            thinking = _text_blocks(data.get("output"), "reasoning", "content")
            stats = _mapping(data.get("stats"))
            limit = params.get("max_tokens", params.get("max_output_tokens"))
            if limit and stats.get("total_output_tokens") == limit:
                if not text.strip():
                    raise ProviderError(f"LM Studio reached max_tokens ({limit}) before answering. "
                                        "Increase the limit or set reasoning to off if supported.")
                notices.append("LM Studio reached the output token limit. The answer may be truncated.")
        else:
            if wire_provider == "ollama":
                if data.get("done") is False:
                    raise ProviderError("Ollama returned an unfinished response; the request was not replayed.", request_may_be_running=True)
                message = data.get("message") or {}
                if not isinstance(message, dict):
                    message = {}
                if message.get("tool_calls"):
                    raise ProviderError("Ollama returned a tool call, not a final caption. Tool execution is not supported.")
                if data.get("done_reason") == "length":
                    notices.append("The response reached its output token limit and may be truncated.")
                thinking = message.get("thinking", "")
            else:
                choices = _items(data.get("choices"))
                message = choices[0].get("message", {}) if choices else {}
                if not isinstance(message, dict):
                    message = {}
                thinking = message.get("reasoning_content", "") or message.get("reasoning", "")
                finish_reason = choices[0].get("finish_reason") if choices else None
                if message.get("refusal") or finish_reason == "content_filter" or any(
                    part.get("type") == "refusal" for part in _items(message.get("content"))
                ):
                    raise ProviderError(f"{self.provider} declined this request; no caption was produced.")
                if finish_reason in ("tool_calls", "function_call"):
                    raise ProviderError(f"{self.provider} returned a tool call, not a final caption. Tool execution is not supported.")
                if finish_reason == "length":
                    notices.append("The response reached its output token limit and may be truncated.")
            text = message.get("content", "") or ""
            if isinstance(text, list):
                text = _text_blocks(text, "text", "text")
        thinking = thinking if isinstance(thinking, str) else ""
        if not thinking and isinstance(text, str):
            leading_thoughts = []
            while match := re.match(r"^\s*<think>(.*?)</think>\s*", text, re.DOTALL):
                leading_thoughts.append(match.group(1).strip())
                text = text[match.end():]
            thinking = "\n\n".join(leading_thoughts)
            if text.lstrip().startswith("<think>"):
                raise ProviderError(f"{self.provider} returned unfinished thinking without final text. Increase max_tokens or lower the thinking budget.")
        if not isinstance(text, str) or not text.strip():
            if thinking:
                raise ProviderError(f"{self.provider} returned reasoning without a final answer. Increase max_tokens or reduce reasoning.")
            raise ProviderError(f"{self.provider} returned no final text. Check the model, token limit, and any refusal in the server logs.")
        if "json_schema" in params:
            try:
                parse_json(text)
            except ValueError:
                raise ProviderError("Invalid structured output. Check model support for JSON Schema and increase max_tokens if truncated.") from None
        usage = data.get("usage") or data.get("stats") or {}
        if wire_provider == "ollama":
            usage = {key: data[key] for key in ("prompt_eval_count", "prompt_eval_cached_count", "eval_count",
                                               "prompt_eval_duration", "eval_duration", "load_duration", "total_duration")
                     if isinstance(data.get(key), (int, float)) and not isinstance(data[key], bool)
                     and (isinstance(data[key], int) or math.isfinite(data[key]))}
        return Generation(text, thinking, usage if isinstance(usage, dict) else {}, notices,
                          self.last_model_id or "")
