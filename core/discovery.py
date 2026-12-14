"""Explicit, bounded model discovery for the loader's refresh button."""

import asyncio
import re

from aiohttp import web

from .http import NetworkPolicyError, local_host
from .json_utils import parse_json
from .providers import DEFAULT_KEY_ENVS, ModelConfig, Provider, ProviderError

DISCOVERY_TIMEOUT = 10


async def discover_models(request):
    """Return model IDs and vision flags, never credentials or provider metadata."""
    if request.content_type != "application/json":
        return web.json_response({"models": [], "error": "Send discovery settings as application/json."}, status=415)
    try:
        payload = await request.json(loads=parse_json)
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object.")
        provider = payload.get("provider", "lmstudio")
        if not isinstance(provider, str) or provider not in DEFAULT_KEY_ENVS:
            raise ValueError("Choose a supported provider.")
        base_url = payload.get("base_url", "")
        api_key_env = payload.get("api_key_env", "")
        if not isinstance(base_url, str) or len(base_url) > 2048:
            raise ValueError("The server URL must be a string of at most 2048 characters.")
        if not isinstance(api_key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,127}|", api_key_env):
            raise ValueError("API key setting must name an environment variable.")
        vision_only = payload.get("vision_only", False)
        if not isinstance(vision_only, bool):
            raise ValueError("Vision filter must be true or false.")
        config = ModelConfig(
            provider=provider,
            base_url=base_url.strip(),
            model="",
            api_key_env=api_key_env,
            timeout=DISCOVERY_TIMEOUT,
            allow_external=payload.get("allow_external", False),
        )
        client = Provider(config)
    except NetworkPolicyError as exc:
        return web.json_response({"models": [], "error": str(exc)}, status=403)
    except (ValueError, TypeError):
        return web.json_response(
            {"models": [], "error": "Invalid discovery settings. Check provider, server URL and API key environment variable name."},
            status=400,
        )

    try:
        models = await asyncio.wait_for(client.list_models(), DISCOVERY_TIMEOUT)
    except asyncio.TimeoutError:
        return web.json_response(
            {"models": [], "error": "Model discovery timed out. Check that the server is running and reachable."},
            status=504,
        )
    except ProviderError as exc:
        message = {
            401: "Authentication failed. Check the API key environment variable on the ComfyUI server.",
            403: "Model access was denied. Check the API key permissions.",
            404: "The model-list endpoint was not found. Check the provider and server URL.",
            429: "Model discovery is rate limited. Try again later.",
        }.get(exc.status, "Could not list models. Check the server URL, API key environment variable and provider access.")
        return web.json_response({"models": [], "error": message}, status=502)
    except Exception:
        # Provider responses may contain prompts, credentials or URLs with secrets.
        return web.json_response(
            {"models": [], "error": "Could not list models. Check the server URL, API key environment variable and provider access."},
            status=502,
        )
    unique = {}
    for model in models:
        if model.id and (not vision_only or model.vision is not False):
            item = {"id": model.id, "name": model.name, "vision": model.vision}
            if provider == "lmstudio" and model.reasoning_options:
                item["reasoning"] = model.reasoning_options
            unique[model.id] = item
    return web.json_response({"models": list(unique.values())})


async def discover_legacy_models(request):
    """Refresh the legacy v0 dropdown only when its button is pressed."""
    if request.content_type != "application/json":
        return web.json_response({"models": [], "error": "Send discovery settings as application/json."}, status=415)
    try:
        payload = await request.json(loads=parse_json)
        if not isinstance(payload, dict):
            raise ValueError("Expected an object.")
        host = payload.get("host", "127.0.0.1")
        port = payload.get("port", 1234)
        if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9.-]{1,253}|\[[A-Fa-f0-9:]+\]", host):
            raise ValueError("Invalid host.")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("Invalid port.")
    except (ValueError, TypeError):
        return web.json_response({"models": [], "error": "Enter a hostname and a port from 1 to 65535."}, status=400)

    try:
        token = "LM_API_TOKEN" if local_host(host.lower().strip("[]")) else ""
        config = ModelConfig("openai_compatible", f"http://{host}:{port}/api/v0", "", token, DISCOVERY_TIMEOUT,
                             allow_external=payload.get("allow_external", False))
        models = await asyncio.wait_for(Provider(config).list_models(), DISCOVERY_TIMEOUT)
    except NetworkPolicyError as exc:
        return web.json_response({"models": [], "error": str(exc)}, status=403)
    except Exception:
        return web.json_response({"models": [], "error": "Could not list legacy models. Check LM Studio's host and port."}, status=502)
    options = []
    for model in models:
        kind = str(model.metadata.get("type") or model.metadata.get("model_type", "")).lower()
        if kind in {"llm", "vlm"}:
            option = f"{model.id} [{kind}]"
            options.append({"id": option, "name": option, "vision": kind == "vlm"})
    return web.json_response({"models": options})


def register_routes():
    """Register once after ComfyUI creates PromptServer, without network access."""
    from server import PromptServer

    routes = PromptServer.instance.routes
    for path, handler in (("/autocaption/models", discover_models), ("/autocaption/legacy-models", discover_legacy_models)):
        if not any(getattr(route, "method", None) == "POST" and route.path == path for route in routes):
            routes.post(path)(handler)
