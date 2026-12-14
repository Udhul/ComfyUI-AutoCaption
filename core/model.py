"""Execution-scoped provider resources; cached graph handles never own a socket or VRAM."""

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass
from weakref import WeakValueDictionary

from .http import check_destination
from .providers import ModelConfig, Provider

logger = logging.getLogger(__name__)
_endpoint_locks = WeakValueDictionary()


@dataclass(frozen=True)
class ModelHandle:
    """Reusable connection settings, safe to retain in ComfyUI's output cache."""

    config: ModelConfig
    release_comfy: bool = False
    target_free_bytes: int = 0
    unload_after: bool = False


def endpoint_lock(config):
    """Serialize resource operations on one server without retaining idle handles."""
    key = (asyncio.get_running_loop(), config.provider, config.base_url)
    lock = _endpoint_locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        _endpoint_locks[key] = lock
    return lock


@asynccontextmanager
async def interruptible_lock(lock):
    """Wait for a shared server without making cancellation wait for another request."""
    from comfy import model_management

    while True:
        model_management.throw_exception_if_processing_interrupted()
        try:
            await asyncio.wait_for(lock.acquire(), timeout=0.1)
            break
        except asyncio.TimeoutError:
            continue
    try:
        model_management.throw_exception_if_processing_interrupted()
        yield
    finally:
        lock.release()


async def interruptible(awaitable):
    """Cancel and join an async operation when ComfyUI receives an interrupt."""
    from comfy import model_management

    task = asyncio.ensure_future(awaitable)
    try:
        while not task.done():
            model_management.throw_exception_if_processing_interrupted()
            await asyncio.wait({task}, timeout=0.1)
        model_management.throw_exception_if_processing_interrupted()
        return await task
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@dataclass
class ModelSession:
    """One execution's current server instance and user-visible lifecycle notes."""

    provider: Provider
    model_id: str
    warnings: list[str]
    used: bool = False
    uncertain: bool = False

    async def request(self, awaitable):
        """Track uncertainty only when interrupted during provider work."""
        from comfy import model_management

        try:
            return await interruptible(awaitable)
        except (asyncio.CancelledError, model_management.InterruptProcessingException):
            self.uncertain = True
            raise
        except Exception as exc:
            self.uncertain |= bool(getattr(exc, "request_may_be_running", False))
            raise


@asynccontextmanager
async def model_session(handle, release_comfy_models=False, unload_after=False):
    """Optionally release local models, acquire a server model, and clean up once."""
    from comfy import model_management

    config = handle.config
    check_destination(config.base_url, config.allow_external)
    unload_after = unload_after or handle.unload_after
    provider = Provider(config)
    manageable = config.provider in {"lmstudio", "ollama"}
    session = ModelSession(provider, config.model, [])
    # Hosted providers have no model lifecycle; their independent requests can overlap.
    lock = endpoint_lock(config) if manageable else asyncio.Lock()
    async with interruptible_lock(lock):
        if release_comfy_models or handle.release_comfy:
            model_management.unload_all_models()
            model_management.soft_empty_cache()
        elif handle.target_free_bytes:
            device = model_management.get_torch_device()
            if device.type == "cpu":
                session.warnings.append("ComfyUI is running on CPU. No VRAM was released.")
            else:
                model_management.free_memory(handle.target_free_bytes, device)
                model_management.soft_empty_cache()
                if model_management.get_free_memory(device) < handle.target_free_bytes:
                    session.warnings.append("ComfyUI could not free the requested amount of VRAM.")
        if not manageable and (config.lifecycle == "managed" or unload_after):
            session.warnings.append("This provider has no model load/unload API; lifecycle controls were ignored.")
        acquired = False
        try:
            if manageable and config.lifecycle == "managed":
                session.model_id = await session.request(provider.load())
                acquired = True
            yield session
        finally:
            if provider.last_model_id:
                session.model_id = provider.last_model_id
                session.used = True
            if manageable and unload_after:
                if session.uncertain:
                    note = "Server completion is unknown after interruption or transport loss; automatic unload was skipped."
                    session.warnings.append(note)
                    logger.warning("AutoCaption: %s", note)
                elif acquired or session.used:
                    try:
                        # A local preprocessing interrupt must not cancel safe
                        # cleanup. The provider still enforces its HTTP timeout.
                        await provider.unload(session.model_id)
                    except Exception as exc:
                        note = f"Model unload failed: {exc}"
                        session.warnings.append(note)
                        logger.warning("AutoCaption: %s", note)
                elif config.provider == "lmstudio":
                    session.warnings.append("No LM Studio instance ID was returned; no model was unloaded.")


async def unload_handle(handle):
    """Unload only this handle's selected model; never evict unrelated server models."""
    config = handle.config
    if config.provider not in {"lmstudio", "ollama"}:
        return "This provider has no model unload API."
    async with interruptible_lock(endpoint_lock(config)):
        provider = Provider(config)
        if config.provider == "ollama":
            await interruptible(provider.unload(config.model))
            return f"Unloaded {config.model}."
        models = await interruptible(provider.list_models())
        identifiers = []
        for model in models:
            instances = model.metadata.get("loaded_instances")
            instances = instances if isinstance(instances, list) else []
            for instance in instances:
                if not isinstance(instance, dict):
                    continue
                identifier = instance.get("id") or instance.get("instance_id")
                if not isinstance(identifier, str) or not identifier:
                    continue
                if identifier == config.model:
                    identifiers = [identifier]
                    break
                if model.id == config.model and identifier:
                    identifiers.append(identifier)
            if config.model in identifiers:
                identifiers = [config.model]
                break
        if len(identifiers) > 1:
            return "Multiple instances of this model are loaded; enable Unload LLM after batch on Model Connection to target its instance."
        if not identifiers:
            return "The selected model is not loaded."
        await interruptible(provider.unload(identifiers[0]))
        return f"Unloaded {config.model}."
