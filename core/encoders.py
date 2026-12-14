"""Read existing Hugging Face safetensors shards through ComfyUI's native encoders."""

import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import traceback

import folder_paths
from safetensors import SafetensorError, safe_open

INDEX_SUFFIX = ".safetensors.index.json"
PACKED_WEIGHT_NAMES = {"qweight", "qzeros", "g_idx", "weight_packed", "weight_scale", "weight_zero_point", "weight_g_idx"}


def _check_unquantized_config(root, index):
    """A native architecture signature does not make packed HF weights compatible."""
    config = index.parent / "config.json"
    if not config.exists():
        return
    if not folder_paths.is_within_directory(str(root), str(config)):
        raise ValueError("Encoder config leaves its configured text_encoders directory.")
    try:
        with config.open(encoding="utf-8") as stream:
            document = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read encoder config.json: {exc}.") from None
    if not isinstance(document, dict):
        raise ValueError("Encoder config.json must contain an object.")
    if document.get("quantization_config") is not None:
        raise ValueError("Quantized Hugging Face shards require their own compatible loader. Use ordinary BF16/FP16/FP32 safetensors here, or a supported GGUF with ComfyUI-GGUF.")


def _relative_name(value, suffix):
    """Accept portable relative model names, never index-controlled path escapes."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value or "\x00" in value:
        raise ValueError("Encoder paths must be relative names with forward slashes.")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not value.endswith(suffix):
        raise ValueError(f"Choose a relative {suffix} file inside a configured text_encoders directory.")
    return path


def list_indexes():
    """Discover index files without opening weights, following no directory links."""
    found = set()
    for directory in folder_paths.get_folder_paths("text_encoders"):
        root = Path(directory)
        for parent, directories, files in os.walk(root, followlinks=False):
            directories[:] = [name for name in directories if name != ".git"]
            for name in files:
                path = Path(parent, name)
                if name.endswith(INDEX_SUFFIX) and folder_paths.is_within_directory(str(root), str(path)):
                    found.add(path.relative_to(root).as_posix())
    return sorted(found)


def resolve_index(name):
    """Resolve an index using configured root order, preserving snapshot symlinks."""
    relative = _relative_name(name, INDEX_SUFFIX)
    for directory in folder_paths.get_folder_paths("text_encoders"):
        root = Path(directory).resolve()
        candidate = root / str(relative)
        if candidate.is_file() and folder_paths.is_within_directory(str(root), str(candidate)):
            # Relative shard names belong to the snapshot, even if its index is a
            # symlink into a Hugging Face cache's blobs directory.
            return root, candidate
    raise ValueError("Encoder index was not found inside a configured text_encoders directory. Add its model directory to extra_model_paths.yaml and refresh.")


def _unique_object(pairs):
    """Reject duplicate JSON keys instead of silently losing tensor assignments."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Encoder index contains a duplicate key: {key}.")
        result[key] = value
    return result


def index_files(name):
    """Validate an index and its contained safetensors files without loading tensors."""
    root, path = resolve_index(name)
    _check_unquantized_config(root, path)
    try:
        with path.open(encoding="utf-8") as stream:
            document = json.load(stream, object_pairs_hook=_unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read encoder index {name}: {exc}.") from None
    mapping = document.get("weight_map") if isinstance(document, dict) else None
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Encoder index must contain a nonempty weight_map object.")
    expected = {}
    for tensor, filename in mapping.items():
        if not isinstance(tensor, str) or not tensor:
            raise ValueError("Encoder index tensor names must be nonempty strings.")
        if tensor.rsplit(".", 1)[-1] in PACKED_WEIGHT_NAMES:
            raise ValueError("Packed or quantized tensor weights require their own compatible loader. Use ordinary BF16/FP16/FP32 safetensors here, or a supported GGUF with ComfyUI-GGUF.")
        if not isinstance(filename, str):
            raise ValueError("Encoder shard filenames must be strings.")
        expected.setdefault(filename, set()).add(tensor)
    shards = {}
    # An index contains thousands of tensor names but only a few shard files.
    # Resolve and stat each file once, including expensive cache symlink checks.
    for filename in expected:
        relative = _relative_name(filename, ".safetensors")
        shard = path.parent / str(relative)
        if not folder_paths.is_within_directory(str(root), str(shard)):
            raise ValueError("Encoder shard leaves its configured text_encoders directory. For Hugging Face caches, register the parent containing both snapshots and blobs.")
        if not shard.is_file():
            raise ValueError(f"Encoder shard is missing: {filename}.")
        shards[filename] = shard
    if len({path.resolve() for path in shards.values()}) != len(shards):
        raise ValueError("Encoder index refers to the same shard through multiple names.")
    return path, shards, expected


def _source_stamp(path):
    """Notice replacement as well as modification, even when mtime is preserved."""
    stat = path.stat()
    return (str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


def source_fingerprint(name):
    """Invalidate a cached CLIP when the index or any shard changes on disk."""
    index, shards, _ = index_files(name)
    records = []
    config = index.parent / "config.json"
    for path in [index, *shards.values(), *([config] if config.is_file() else [])]:
        records.append(_source_stamp(path))
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def load_sharded_state_dict(name):
    """Validate complete tensor accounting, then assemble one native state dictionary."""
    from comfy import model_management, utils

    _, shards, expected = index_files(name)
    stamps = {}
    for filename, path in shards.items():
        model_management.throw_exception_if_processing_interrupted()
        stamps[filename] = _source_stamp(path)
        try:
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                names = set(handle.keys())
                for tensor in names:
                    if tensor.endswith((".weight", ".bias")) and handle.get_slice(tensor).get_dtype() not in {"BF16", "F16", "F32"}:
                        raise ValueError("Encoder weights must be ordinary BF16/FP16/FP32 tensors. Packed and quantized weights require a compatible loader.")
        except (OSError, ValueError, SafetensorError) as exc:
            raise ValueError(f"Cannot read safetensors shard {filename}: {exc}.") from None
        if _source_stamp(path) != stamps[filename]:
            raise ValueError(f"Encoder shard {filename} changed while validating; retry with a stable snapshot.")
        if names != expected[filename]:
            missing = expected[filename] - names
            extra = names - expected[filename]
            raise ValueError(f"Encoder shard {filename} does not match its index ({len(missing)} missing, {len(extra)} unexpected tensors). Use a complete, matching model snapshot.")

    state, current = {}, None
    try:
        for filename, path in shards.items():
            model_management.throw_exception_if_processing_interrupted()
            if _source_stamp(path) != stamps[filename]:
                raise ValueError(f"Encoder shard {filename} changed while loading; retry with a stable snapshot.")
            current = utils.load_torch_file(str(path), safe_load=True)
            if set(current) != expected[filename] or _source_stamp(path) != stamps[filename]:
                raise ValueError(f"Encoder shard {filename} changed while loading; retry with a stable snapshot.")
            state.update(current)
            current = None
        if any(_source_stamp(shards[filename]) != stamp for filename, stamp in stamps.items()):
            raise ValueError("Encoder checkpoint changed while loading; retry with a stable snapshot.")
        return state
    except BaseException as exc:
        state.clear()
        if current is not None:
            current.clear()
        traceback.clear_frames(exc.__traceback__)
        raise


def validate_native_state_dict(state, clip_type):
    """Require every native encoder tensor before allocating the real model.

    ComfyUI's ordinary loader only logs missing weights. A zero-storage meta
    model lets its own normalization and load_sd check names and shapes strictly
    without duplicating architecture definitions or loading weights twice.
    """
    import torch
    from comfy import model_management, ops, sd

    class ValidationOps(ops.manual_cast):
        # Native lazy ops can fill missing weights, hiding them on a second load.
        # Use ordinary PyTorch checks only for this zero-storage validation model.
        class Linear(ops.manual_cast.Linear):
            _load_from_state_dict = torch.nn.Module._load_from_state_dict

        class Embedding(ops.manual_cast.Embedding):
            _load_from_state_dict = torch.nn.Module._load_from_state_dict

    # Native tokenizers decode these serialized assets rather than tensor math.
    assets = {"spiece_model", "tekken_model", "tokenizer_json", "yue2_tokenizer_json"}
    meta_states = [{key: value if key in assets else value.to(device="meta") for key, value in state.items()}]
    try:
        model_management.throw_exception_if_processing_interrupted()
        # The context also keeps native lazy-loading fallback allocations on meta.
        with torch.device("meta"):
            probe = sd.load_text_encoder_state_dicts(
                state_dicts=meta_states, embedding_directory=[], clip_type=clip_type,
                model_options={"initial_device": torch.device("meta"), "load_device": torch.device("cpu"),
                               "offload_device": torch.device("cpu"), "dtype": torch.float32,
                               "custom_operations": ValidationOps},
                disable_dynamic=True,
            )
            if any(not parameter.is_meta for parameter in probe.cond_stage_model.parameters()):
                raise ValueError("This native encoder cannot be validated without allocating weights; use its dedicated loader.")
            missing, _ = probe.load_sd(meta_states[0])
        if missing:
            examples = ", ".join(missing[:3])
            raise ValueError(f"Encoder checkpoint is incomplete for the selected native type: {len(missing)} missing tensors ({examples}). Use a complete matching checkpoint.")
    finally:
        for part in meta_states:
            part.clear()


def load_sharded_encoder(name, encoder_type, device="default", disable_dynamic=False):
    """Delegate architecture, tokenizer, allocation, and offloading to native ComfyUI."""
    import torch
    from comfy import model_management, sd

    try:
        clip_type = sd.CLIPType[encoder_type.upper()]
    except (AttributeError, KeyError):
        raise ValueError("Choose a supported native ComfyUI encoder type.") from None
    if device not in {"default", "cpu"}:
        raise ValueError("Encoder device must be default or cpu.")
    options = {}
    if device == "cpu":
        options["load_device"] = options["offload_device"] = torch.device("cpu")
    state = load_sharded_state_dict(name)
    try:
        model_management.throw_exception_if_processing_interrupted()
        try:
            native_type = sd.detect_te_model(state)
        except (KeyError, IndexError):
            raise ValueError("Encoder checkpoint has incomplete or malformed architecture signatures. Use a complete checkpoint matching the selected native encoder type.") from None
        if native_type is None and "transformer.resblocks.0.ln_1.weight" not in state:
            raise ValueError("ComfyUI does not recognize this encoder architecture. Use an exact checkpoint supported by your diffusion model; GGUF, AWQ and GPTQ require their own compatible loaders.")
        validate_native_state_dict(state, clip_type)
        model_management.throw_exception_if_processing_interrupted()
        clip = sd.load_text_encoder_state_dicts(
            state_dicts=[state], embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=clip_type, model_options=options, disable_dynamic=disable_dynamic,
        )
    except BaseException as exc:
        state.clear()
        # Failed native constructor frames can otherwise retain whole models.
        traceback.clear_frames(exc.__traceback__)
        raise
    clip.patcher.cached_patcher_init = (reload_sharded_patcher, (name, encoder_type, device))
    return clip


def reload_sharded_patcher(name, encoder_type, device="default", disable_dynamic=False):
    """Rebuild the native patcher for ComfyUI delegation and device cloning."""
    return load_sharded_encoder(name, encoder_type, device, disable_dynamic).patcher
