"""Check an installed ComfyUI-GGUF with tiny fixtures; never construct a model.

This optional integration check needs the real ComfyUI and ComfyUI-GGUF sources
and their dependencies. It does not download anything. See docs/encoders.md.
"""

import argparse
import importlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def revision(path):
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else "unversioned source"


def write_fixture(path):
    import gguf
    import numpy as np

    # Deliberately incomplete: enough tensors to exercise native recognition,
    # never enough to instantiate or run Qwen3-4B.
    query = np.linspace(-1, 1, 32 * 2560, dtype=np.float32).reshape(32, 2560)
    quantized = gguf.quants.quantize(query, gguf.GGMLQuantizationType.Q8_0)
    writer = gguf.GGUFWriter(path, "qwen3")
    writer.add_tensor("token_embd.weight", np.zeros((16, 2560), dtype=np.float16))
    writer.add_tensor("blk.0.ffn_norm.weight", np.ones(2560, dtype=np.float32))
    writer.add_tensor("blk.0.attn_q_norm.weight", np.ones(128, dtype=np.float32))
    writer.add_tensor("blk.0.attn_k_norm.weight", np.ones(128, dtype=np.float32))
    writer.add_tensor("output_norm.weight", np.ones(2560, dtype=np.float32))
    writer.add_tensor("blk.0.attn_q.weight", quantized, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return query, gguf.quants.dequantize(quantized, gguf.GGMLQuantizationType.Q8_0)


def check(comfy_path, gguf_path, fixture_dir):
    import gguf
    import numpy as np
    import torch

    sys.path.insert(0, str(comfy_path))
    from comfy.cli_args import args

    args.cpu = True
    import comfy.sd
    import folder_paths

    fixture = fixture_dir / "synthetic-qwen3-Q8_0.gguf"
    original, expected = write_fixture(fixture)
    folder_paths.add_model_folder_path("text_encoders", str(fixture_dir))

    package_name = "autocaption_gguf_check"
    spec = importlib.util.spec_from_file_location(package_name, gguf_path / "__init__.py")
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = plugin
    spec.loader.exec_module(plugin)
    dequant = importlib.import_module(package_name + ".dequant")

    loader_class = plugin.NODE_CLASS_MAPPINGS["CLIPLoaderGGUF"]
    schema = loader_class.INPUT_TYPES()["required"]
    assert fixture.name in schema["clip_name"][0], "Shared text_encoders path was not discovered"
    assert {"lumina2", "flux2"} <= set(schema["type"][0]), "Native encoder profiles missing"
    resolved = folder_paths.get_full_path("clip", fixture.name)
    assert resolved and Path(resolved).samefile(fixture), "Shared model path changed"

    # Exercise the real plugin's file-loading boundary, stopping before its
    # load_patcher method (which would construct an actual model).
    state, = loader_class().load_data([resolved])
    assert set(state) == {
        "model.embed_tokens.weight",
        "model.layers.0.post_attention_layernorm.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.k_norm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.norm.weight",
    }, "Qwen3 tensor-name mapping changed"
    assert comfy.sd.detect_te_model(state) == comfy.sd.TEModel.QWEN3_4B
    assert state["model.embed_tokens.weight"].shape == (16, 2560)
    tensor = state["model.layers.0.self_attn.q_proj.weight"]
    assert tensor.tensor_type == gguf.GGMLQuantizationType.Q8_0
    assert tensor.shape == original.shape
    actual = dequant.dequantize_tensor(
        tensor, dtype=torch.float32, dequant_dtype="target"
    ).cpu().numpy()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(actual, original, rtol=0, atol=0.005)
    assert list(fixture_dir.iterdir()) == [fixture], "Unexpected converted model file"


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf-path", required=True, type=Path, help="Existing ComfyUI-GGUF checkout")
    parser.add_argument(
        "--comfy-path", type=Path,
        default=os.environ.get("COMFYUI_PATH", project.parent / "runtime" / "ComfyUI"),
        help="Existing ComfyUI checkout (or COMFYUI_PATH)",
    )
    options = parser.parse_args()
    comfy_path, gguf_path = options.comfy_path.resolve(), options.gguf_path.resolve()
    if not (comfy_path / "comfy" / "sd.py").is_file():
        parser.error("--comfy-path must contain the installed ComfyUI source")
    if not (gguf_path / "loader.py").is_file() or not (gguf_path / "__init__.py").is_file():
        parser.error("--gguf-path must contain the installed ComfyUI-GGUF source")
    work = project / "work"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gguf-check-", dir=work) as directory:
        check(comfy_path, gguf_path, Path(directory))
    print(f"ComfyUI: {revision(comfy_path)}")
    print(f"ComfyUI-GGUF: {revision(gguf_path)}; gguf: {importlib.metadata.version('gguf')}")
    print("PASS: shared file discovery, Qwen3 mapping, native recognition, Q8_0 decoding.")
    print("No model construction or inference; this does not prove encoder-output equivalence.")


if __name__ == "__main__":
    main()
