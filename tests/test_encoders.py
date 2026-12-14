"""Synthetic shard I/O and native-loader boundaries, without constructing an LLM."""

import gc
import json
import os
from types import SimpleNamespace
import weakref

import pytest
from safetensors.torch import save_file
import torch

from autocaption.core import encoders
from autocaption.nodes.encoders import ShardedTextEncoderLoader
from comfy import model_management, sd, utils


@pytest.fixture
def roots(tmp_path, monkeypatch):
    folder = tmp_path / "models"
    folder.mkdir()
    original = encoders.folder_paths.get_folder_paths
    monkeypatch.setattr(encoders.folder_paths, "get_folder_paths", lambda kind: [str(folder)] if kind == "text_encoders" else original(kind))
    return folder


def checkpoint(root, tensors=None, name="encoder"):
    directory = root / name
    directory.mkdir(parents=True)
    parts = tensors or [
        {"model.layers.0.post_attention_layernorm.weight": torch.zeros(2560)},
        {"model.layers.0.self_attn.q_norm.weight": torch.ones(128)},
    ]
    mapping = {}
    for number, values in enumerate(parts, 1):
        filename = f"model-{number:05}-of-{len(parts):05}.safetensors"
        save_file(values, directory / filename)
        mapping.update({key: filename for key in values})
    index = directory / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": mapping}), encoding="utf-8")
    return index.relative_to(root).as_posix(), index


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_assemble_real_safetensors_and_detect_native_qwen3(roots, dtype):
    name, index = checkpoint(roots, [
        {"model.layers.0.post_attention_layernorm.weight": torch.zeros(2560, dtype=dtype)},
        {"model.layers.0.self_attn.q_norm.weight": torch.ones(128, dtype=dtype)},
    ])
    original_files = {path: path.read_bytes() for path in index.parent.iterdir()}
    merged = encoders.load_sharded_state_dict(name)
    assert sd.detect_te_model(merged) is sd.TEModel.QWEN3_4B
    assert set(merged) == {"model.layers.0.post_attention_layernorm.weight", "model.layers.0.self_attn.q_norm.weight"}
    torch.testing.assert_close(merged["model.layers.0.post_attention_layernorm.weight"], torch.zeros(2560, dtype=dtype))
    torch.testing.assert_close(merged["model.layers.0.self_attn.q_norm.weight"], torch.ones(128, dtype=dtype))
    assert {path: path.read_bytes() for path in index.parent.iterdir()} == original_files
    assert encoders.list_indexes() == [name]


@pytest.mark.parametrize("encoder_type", ["flux2", "lumina2"])
def test_native_constructor_receives_one_encoder_and_reload_factory(roots, monkeypatch, encoder_type):
    name, index = checkpoint(roots)
    calls = []

    def construct(target, **kwargs):
        calls.append((target, kwargs))
        return SimpleNamespace(patcher=SimpleNamespace())

    # Exercise native dispatch, tokenizer selection, and parameter accounting;
    # replace only the constructor that would allocate a full language model.
    monkeypatch.setattr(sd, "CLIP", construct)
    monkeypatch.setattr(encoders, "validate_native_state_dict", lambda *args: None)
    clip = ShardedTextEncoderLoader.execute(name, encoder_type, "cpu").result[0]
    target, arguments = calls[0]
    assert len(calls) == 1 and len(arguments["state_dict"]) == 1
    assert len(arguments["state_dict"][0]) == 2
    assert target.tokenizer.__name__ == ("KleinTokenizer" if encoder_type == "flux2" else "ZImageTokenizer")
    assert arguments["parameters"] == 2688
    assert arguments["model_options"]["load_device"] == torch.device("cpu")
    assert arguments["model_options"]["offload_device"] == torch.device("cpu")
    factory, arguments = clip.patcher.cached_patcher_init
    assert arguments == (name, encoder_type, "cpu")
    # Reloading must re-read the shared source, not reuse retained tensor state.
    save_file({"model.layers.0.self_attn.q_norm.weight": torch.full((128,), 3.0)},
              index.parent / "model-00002-of-00002.safetensors")
    reloaded = factory(*arguments, disable_dynamic=True)
    assert reloaded.cached_patcher_init[0] is encoders.reload_sharded_patcher
    assert calls[1][1]["disable_dynamic"] is True
    torch.testing.assert_close(calls[1][1]["state_dict"][0]["model.layers.0.self_attn.q_norm.weight"],
                               torch.full((128,), 3.0))


def test_replacing_shard_invalidates_cache_when_size_and_mtime_are_preserved(roots):
    name, index = checkpoint(roots)
    shard = next(index.parent.glob("*.safetensors"))
    original = shard.stat()
    first = encoders.source_fingerprint(name)
    replacement = index.parent / "replacement.safetensors"
    replacement.write_bytes(shard.read_bytes())
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    os.replace(replacement, shard)
    assert shard.stat().st_size == original.st_size
    assert shard.stat().st_mtime_ns == original.st_mtime_ns
    assert first != encoders.source_fingerprint(name)


@pytest.mark.parametrize("filename", ["../outside.safetensors", "/outside.safetensors", "model.bin", "sub\\model.safetensors"])
def test_shard_path_traversal_and_pickle_rejected(roots, filename):
    name, path = checkpoint(roots)
    path.write_text(json.dumps({"weight_map": {"tensor": filename}}))
    with pytest.raises(ValueError):
        encoders.index_files(name)


def test_symlinks_outside_registered_root_are_rejected(roots, tmp_path, symlink):
    name, path = checkpoint(roots)
    shard = next(path.parent.glob("*.safetensors"))
    outside = tmp_path / "outside.safetensors"
    shard.rename(outside)
    symlink(shard, outside)
    with pytest.raises(ValueError, match="leaves"):
        encoders.index_files(name)


def test_cancel_between_shards_releases_loaded_dictionary(roots, monkeypatch):
    name, _ = checkpoint(roots)
    actual = utils.load_torch_file
    tensors = []
    cancelled = False

    def load(*args, **kwargs):
        nonlocal cancelled
        values = actual(*args, **kwargs)
        tensors.extend(weakref.ref(value) for value in values.values())
        cancelled = True
        return values

    def interrupt():
        if cancelled:
            raise model_management.InterruptProcessingException()

    monkeypatch.setattr(utils, "load_torch_file", load)
    monkeypatch.setattr(model_management, "throw_exception_if_processing_interrupted", interrupt)
    with pytest.raises(model_management.InterruptProcessingException):
        encoders.load_sharded_state_dict(name)
    gc.collect()
    assert len(tensors) == 1
    assert all(reference() is None for reference in tensors)


def native_meta_state(family):
    """Get official complete parameter shapes without allocating model weights."""
    from comfy import sd1_clip
    from comfy.text_encoders import qwen_image, qwen_image21, z_image

    model = {"qwen3": z_image.Qwen3_4BModel, "qwen25vl": qwen_image.Qwen25_7BVLIModel,
             "qwen3vl": qwen_image21.QwenImage21Qwen3VLClipModel,
             "clip": sd1_clip.SDClipModel}[family]
    with torch.device("meta"):
        state = model(device=torch.device("meta"), dtype=torch.float32).transformer.state_dict()
    if family == "qwen3vl":
        # Restore Hugging Face prefixes that native Qwen3-VL detection expects.
        state = utils.state_dict_prefix_replace(state, {"model.lm_head.": "lm_head.", "model.": "model.language_model.", "visual.": "model.visual."})
    return state


@pytest.mark.parametrize("family,encoder_type", [("qwen3", "LUMINA2"), ("qwen3", "FLUX2"), ("qwen25vl", "QWEN_IMAGE"), ("qwen3vl", "QWEN_IMAGE"), ("clip", "STABLE_DIFFUSION")])
def test_complete_native_shapes_pass_without_real_model_allocations(family, encoder_type, monkeypatch):
    state = native_meta_state(family)
    assert all(value.is_meta for value in state.values())
    original_names = set(state)
    monkeypatch.setattr(model_management, "load_models_gpu", lambda *a, **k: pytest.fail("metadata validation must not load a model"))
    encoders.validate_native_state_dict(state, sd.CLIPType[encoder_type])
    assert set(state) == original_names


@pytest.mark.parametrize("lazy_loading", [False, True])
def test_missing_core_weights_rejected_even_with_native_lazy_loading(lazy_loading, monkeypatch):
    from comfy import memory_management

    state = native_meta_state("qwen3")
    del state["model.embed_tokens.weight"]
    del state["model.layers.0.self_attn.q_proj.weight"]
    monkeypatch.setattr(memory_management, "aimdo_enabled", lazy_loading)
    with pytest.raises(ValueError, match="2 missing tensors.*model.embed_tokens.weight.*q_proj.weight"):
        encoders.validate_native_state_dict(state, sd.CLIPType.LUMINA2)


def test_openclip_shards_reach_native_completeness_check(roots, monkeypatch):
    name, _ = checkpoint(roots, [{"transformer.resblocks.0.ln_1.weight": torch.zeros(768)}])
    actual = sd.CLIP

    def construct(*args, **kwargs):
        assert kwargs["model_options"]["initial_device"] == torch.device("meta")
        return actual(*args, **kwargs)

    monkeypatch.setattr(sd, "CLIP", construct)
    with pytest.raises(ValueError, match="checkpoint is incomplete"):
        encoders.load_sharded_encoder(name, "stable_diffusion")
