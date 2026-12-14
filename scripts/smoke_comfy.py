"""Run real ComfyUI queues against deterministic loopback REST fixtures, no inference."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
from io import BytesIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time

import requests
from PIL import Image, ImageColor


class FixtureHandler(BaseHTTPRequestHandler):
    """Emulate only the documented REST operations used by the smoke graphs."""

    def log_message(self, *args):
        pass

    def reply(self, value, status=200):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/v1/models":
            self.reply({"data": [{"id": "fixture-model"}]})
        elif self.path == "/api/v1/models":
            instances = [{"id": self.server.loaded, "config": {}}] if self.server.loaded else []
            self.reply({"models": [
                {"key": "fixture-model", "type": "llm", "capabilities": {"vision": True},
                 "loaded_instances": instances},
                {"key": "unrelated-model", "type": "llm", "loaded_instances": [{"id": "unrelated-instance"}]},
            ]})
        else:
            self.reply({"error": {"message": "Unexpected fixture route"}}, 404)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.calls.append((self.path, payload))
        if self.path == "/v1/chat/completions":
            if payload["model"].startswith("fixture-instance-") and payload["model"] != self.server.loaded:
                self.reply({"error": {"message": "Requested instance is not loaded"}}, 400)
                return
            content = payload["messages"][-1]["content"]
            prompt = content if isinstance(content, str) else content[0]["text"]
            if prompt == "fixture-failure.png":
                self.reply({"error": {"code": "unsupported_parameter"}}, 400)
                return
            text = json.dumps({"caption": prompt}) if "response_format" in payload else "fixture:" + prompt
            self.reply({"choices": [{"message": {"content": text}}]})
        elif self.path == "/api/v1/models/load":
            self.server.loads += 1
            self.server.loaded = f"fixture-instance-{self.server.loads}"
            self.reply({"instance_id": self.server.loaded})
        elif self.path == "/api/v1/chat":
            if payload["model"] != self.server.loaded:
                self.reply({"error": {"message": "Requested model is not loaded"}}, 400)
            else:
                prompt = payload["input"][0]["content"]
                self.reply({"output": [{"type": "message", "content": "fixture:" + prompt}],
                            "model_instance_id": self.server.loaded})
        elif self.path == "/api/v1/models/unload":
            if payload["instance_id"] != self.server.loaded:
                self.reply({"error": {"message": "Refusing unrelated instance unload"}}, 400)
            else:
                self.server.loaded = None
                self.reply({"success": True})
        else:
            self.reply({"error": {"message": "Unexpected fixture route"}}, 404)


def node(info, class_type, **inputs):
    """Populate required widgets from the actual HTTP schema, then set graph inputs."""
    values = {}
    for name, spec in info[class_type]["input"].get("required", {}).items():
        options = spec[1] if len(spec) > 1 else {}
        if "default" in options:
            values[name] = options["default"]
        elif isinstance(spec[0], list) and spec[0]:
            values[name] = spec[0][0]
    return {"class_type": class_type, "inputs": values | inputs}


def queue(session, base, prompt):
    """Submit a graph and return its completed history, including validation errors."""
    response = session.post(base + "/prompt", json={"prompt": prompt}, timeout=5)
    assert response.ok, response.text
    prompt_id = response.json()["prompt_id"]
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        response = session.get(base + "/history/" + prompt_id, timeout=5)
        response.raise_for_status()
        history = response.json()
        if prompt_id in history:
            result = history[prompt_id]
            assert result["status"]["status_str"] == "success", result
            return result
        time.sleep(0.1)
    raise RuntimeError("Fixture workflow did not complete in 20 seconds")


def verify_graphs(info, session, base, provider):
    """Verify discovery, dynamic batches, vision payloads, and cached-handle reload."""
    endpoint = f"http://127.0.0.1:{provider.server_port}"
    response = session.post(base + "/autocaption/models", json={
        "provider": "openai_compatible", "base_url": endpoint + "/v1", "vision_only": True,
        "api_key_env": "AUTOCAPTION_SMOKE_UNUSED_KEY",
    }, timeout=5)
    assert response.ok, response.text
    assert response.json()["models"][0]["id"] == "fixture-model"
    blocked = session.post(base + "/autocaption/models", json={
        "base_url": "https://external.invalid", "allow_external": True,
    }, timeout=5)
    assert blocked.status_code == 403 and "offline policy" in blocked.json()["error"]
    graph = {
        "a": node(info, "AutoCaptionTextAdder", text="cat"),
        "b": node(info, "AutoCaptionTextAdder", text="dog"),
        "batch": node(info, "AutoCaptionBatchCreatorExpanding", **{
            "inputs.input0": ["a", 0], "inputs.input1": ["b", 0],
        }),
        "settings": node(info, "AutoCaptionSettings", temperature=0.3, top_p=0.9, max_tokens=64,
                         output="text", prompt_template="caption:{prompt}"),
        "connection": node(info, "AutoCaptionModelLoader", provider="openai_compatible",
                           base_url=endpoint + "/v1", model="fixture-model", api_key_env="AUTOCAPTION_SMOKE_UNUSED_KEY"),
        "image": node(info, "EmptyImage", width=64, height=64, batch_size=2, color=0),
        "generate": node(info, "AutoCaptionGenerate", model_proxy=["connection", 0],
                         prompt=["batch", 0], image=["image", 0], parameters=["settings", 0],
                         system_prompt="Describe accurately.", seed=11),
        "show": node(info, "AutoCaptionShowText", text=["generate", 0]),
        "status": node(info, "AutoCaptionShowText", text=["generate", 2]),
    }
    result = queue(session, base, graph)
    assert result["outputs"]["show"]["text"] == ["fixture:caption:cat", "fixture:caption:dog"], result
    statuses = [json.loads(item) for item in result["outputs"]["status"]["text"]]
    assert [(status["index"], status["ok"]) for status in statuses] == [(0, True), (1, True)]
    requests_sent = [body for path, body in provider.calls if path == "/v1/chat/completions"]
    assert len(requests_sent) == 2, requests_sent
    for body in requests_sent:
        assert body["temperature"] == 0.3 and body["top_p"] == 0.9 and body["seed"] == 11
        assert body["max_tokens"] == 64 and body["model"] == "fixture-model"
        assert body["messages"][0] == {"role": "system", "content": "Describe accurately."}
        assert body["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/")
    lifecycle_graph = {
        "lm": node(info, "AutoCaptionModelLoader", provider="lmstudio", base_url=endpoint,
                   model="fixture-model", lifecycle="managed", api_key_env="AUTOCAPTION_SMOKE_UNUSED_KEY",
                   comfy_memory="Unload all ComfyUI models", unload_after_execution=True),
        "caption": node(info, "AutoCaptionGenerate", model_proxy=["lm", 0], prompt="first"),
        "show_lm": node(info, "AutoCaptionShowText", text=["caption", 0]),
    }
    first = queue(session, base, lifecycle_graph)
    assert first["outputs"]["show_lm"]["text"] == ["fixture:first"], first
    assert provider.loaded is None and provider.loads == 1
    lifecycle_graph["caption"]["inputs"]["prompt"] = "second"
    second = queue(session, base, lifecycle_graph)
    assert second["outputs"]["show_lm"]["text"] == ["fixture:second"], second
    assert provider.loaded is None and provider.loads == 2
    cached = [entry[1]["nodes"] for entry in second["status"]["messages"] if entry[0] == "execution_cached"]
    assert any("lm" in items for items in cached), "Expected the unchanged model connection to be cached"
    unloaded = [body["instance_id"] for path, body in provider.calls if path.endswith("/unload")]
    assert unloaded == ["fixture-instance-1", "fixture-instance-2"], unloaded
    schema = {"type": "object", "properties": {"caption": {"type": "string"}},
              "required": ["caption"], "additionalProperties": False}
    lifecycle_graph["structured"] = node(info, "AutoCaptionSettings", output="json_schema",
                                          **{"output.schema": json.dumps(schema)})
    lifecycle_graph["caption"]["inputs"].update(prompt="hybrid", seed=17, parameters=["structured", 0])
    call_count = len(provider.calls)
    hybrid = queue(session, base, lifecycle_graph)
    assert json.loads(hybrid["outputs"]["show_lm"]["text"][0]) == {"caption": "hybrid"}, hybrid
    calls = provider.calls[call_count:]
    assert [path for path, _ in calls] == [
        "/api/v1/models/load", "/v1/chat/completions", "/api/v1/models/unload",
    ], calls
    assert calls[1][1]["model"] == calls[2][1]["instance_id"] == "fixture-instance-3"
    assert calls[1][1]["seed"] == 17
    assert calls[1][1]["response_format"]["json_schema"]["schema"] == schema
    assert provider.loaded is None and provider.loads == 3


def payload_image_markers(payload):
    """Decode every outbound frame so correct counts cannot hide wrong images."""
    content = payload["messages"][-1]["content"]
    assert isinstance(content, list), "Expected multimodal content with image frames"
    markers = []
    for part in content:
        if part["type"] == "image_url":
            url = part["image_url"]["url"]
            with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))) as image:
                markers.append((image.size, image.getpixel((0, 0))))
    return markers


def verify_refinement(info, session, base, provider):
    """Chain standard text nodes between caption/refinement, preserving image groups."""
    instructions = ["Keep the colors", "Make it concise"]
    systems = ["First group system", "Second group system"]
    templates = ["first:{prompt}", "second:{prompt}"]
    parameters = [{"temperature": 0.2, "top_p": 0.9, "seed": 21},
                  {"temperature": 0.8, "top_p": 0.5, "seed": 22}]
    schema = {"type": "object", "properties": {"caption": {"type": "string"}},
              "required": ["caption"], "additionalProperties": False}
    graph = {
        "instructions": node(info, "AutoCaptionTextList", text=json.dumps(instructions), format="json"),
        "systems": node(info, "AutoCaptionTextList", text=json.dumps(systems), format="json"),
        "templates": node(info, "AutoCaptionTextList", text=json.dumps(templates), format="json"),
        "parameters": node(info, "AutoCaptionTextList",
                           text=json.dumps([json.dumps(item) for item in parameters]), format="json"),
        "pair": node(info, "EmptyImage", width=64, height=64, batch_size=2, color=0),
        "triple": node(info, "EmptyImage", width=64, height=64, batch_size=3, color=255),
        "groups": node(info, "AutoCaptionBatchCreatorExpanding", **{
            "inputs.input0": ["pair", 0], "inputs.input1": ["triple", 0],
        }),
        "shared_model": node(info, "AutoCaptionModelLoader", provider="openai_compatible",
                             base_url=f"http://127.0.0.1:{provider.server_port}/v1",
                             model="fixture-model", api_key_env="AUTOCAPTION_SMOKE_UNUSED_KEY"),
        "caption_groups": node(info, "AutoCaptionInference", model_proxy=["shared_model", 0],
                               prompt=["instructions", 0], image=["groups", 0], inference_mode="per_batch",
                               parameters=["parameters", 0], system_prompt=["systems", 0],
                               prompt_template=["templates", 0]),
        "combine": node(info, "StringFormat", f_string="Instruction: {a}\nCaption: {b}\nRefine.", **{
            "values.a": ["instructions", 0], "values.b": ["caption_groups", 0],
        }),
        "refine": node(info, "AutoCaptionInference", model_proxy=["shared_model", 0],
                       prompt=["combine", 0], parameters=json.dumps({"json_schema": schema})),
        "extract": node(info, "AutoCaptionJSONExtract", text=["refine", 0], pointer="/caption"),
        "refined_text": node(info, "AutoCaptionShowText", text=["extract", 0]),
    }
    call_count = len(provider.calls)
    result = queue(session, base, graph)
    expected = [f"Instruction: {instruction}\nCaption: fixture:{prefix}:{instruction}\nRefine."
                for instruction, prefix in zip(instructions, ["first", "second"])]
    assert result["outputs"]["refined_text"]["text"] == expected, result
    calls = provider.calls[call_count:]
    assert len(calls) == 4 and all(path == "/v1/chat/completions" for path, _ in calls), calls
    image_groups = [[((64, 64), (0, 0, 0))] * 2, [((64, 64), (0, 0, 255))] * 3]
    for index, (_, body) in enumerate(calls[:2]):
        assert body["messages"][0] == {"role": "system", "content": systems[index]}
        content = body["messages"][-1]["content"]
        assert content[0]["text"] == templates[index].replace("{prompt}", instructions[index])
        assert payload_image_markers(body) == image_groups[index]
        assert all(body[key] == value for key, value in parameters[index].items())
    for index, (_, body) in enumerate(calls[2:]):
        assert body["messages"][-1]["content"] == expected[index]
        assert body["response_format"]["json_schema"]["schema"] == schema

    # A settings list may create variants even when the instruction is singular.
    variants = [{"temperature": value, "seed": index + 31}
                for index, value in enumerate([0.1, 0.3, 0.9])]
    graph["instructions"]["inputs"]["text"] = json.dumps(["One instruction"])
    graph["parameters"]["inputs"]["text"] = json.dumps([json.dumps(item) for item in variants])
    call_count = len(provider.calls)
    result = queue(session, base, graph)
    expected = [f"Instruction: One instruction\nCaption: fixture:{prefix}:One instruction\nRefine."
                for prefix in ["first", "second", "second"]]
    assert result["outputs"]["refined_text"]["text"] == expected, result
    calls = provider.calls[call_count:]
    assert len(calls) == 6, calls
    for index, (_, body) in enumerate(calls[:3]):
        assert body["messages"][0]["content"] == systems[min(index, 1)]
        assert payload_image_markers(body) == [image_groups[0], image_groups[1], image_groups[1]][index]
        assert all(body[key] == value for key, value in variants[index].items())
    assert [body["messages"][-1]["content"] for _, body in calls[3:]] == expected

    graph["instructions"]["inputs"].update(text="", format="lines")
    call_count = len(provider.calls)
    blocked = queue(session, base, graph)
    assert len(provider.calls) == call_count, "Empty text lists must block both generation stages"
    assert "refined_text" not in blocked["outputs"], blocked


def verify_dataset(info, session, base, provider, scratch):
    """Exercise empty pages and mixed-size image/caption round trips through the queue."""
    inputs = scratch / "input" / "fixtures"
    (inputs / "nested").mkdir(parents=True)
    fixtures = [("a_small.png", (3, 5), "red"), ("nested/b_wide.png", (7, 2), "blue")]
    for name, size, color in fixtures:
        Image.new("RGB", size, color).save(inputs / name)
    graph = {
        "dataset": node(info, "AutoCaptionLoadDataset", folder="fixtures", recursive=True,
                        batch_size=2, batch_index=1),
        "dataset_model": node(info, "AutoCaptionModelLoader", provider="openai_compatible",
                              base_url=f"http://127.0.0.1:{provider.server_port}/v1",
                              model="fixture-model", api_key_env="AUTOCAPTION_SMOKE_UNUSED_KEY"),
        "dataset_caption": node(info, "AutoCaptionInference", model_proxy=["dataset_model", 0],
                                prompt="Describe this image.", image=["dataset", 0],
                                prompt_template="caption:{prompt}"),
        "dataset_save": node(info, "AutoCaptionSaveDataset", filenames=["dataset", 1],
                             captions=["dataset_caption", 0], images=["dataset", 0],
                             folder="dataset-results", overwrite=True),
        "dataset_status": node(info, "AutoCaptionShowText", text=["dataset_save", 1]),
    }
    output = scratch / "output"
    call_count, existing = len(provider.calls), set(output.rglob("*"))
    queue(session, base, graph)
    assert len(provider.calls) == call_count, "An empty dataset page must not call a provider"
    assert set(output.rglob("*")) == existing, "An empty dataset page must not write files"

    graph["dataset"]["inputs"]["batch_index"] = 0
    graph["dataset_caption"]["inputs"]["prompt"] = ["dataset", 1]
    result = queue(session, base, graph)
    assert result["outputs"]["dataset_status"]["text"] == ["saved", "saved"], result
    calls = provider.calls[call_count:]
    assert len(calls) == 2 and all(path == "/v1/chat/completions" for path, _ in calls), calls
    assert [payload_image_markers(body) for _, body in calls] == [
        [((3, 5), (255, 0, 0))], [((7, 2), (0, 0, 255))],
    ]
    for name, size, color in fixtures:
        image_path = output / "dataset-results" / name
        assert image_path.with_suffix(".txt").read_text(encoding="utf-8") == "fixture:caption:" + name
        with Image.open(image_path) as image:
            assert image.size == size and image.getpixel((0, 0)) == ImageColor.getrgb(color)

    changed = inputs / "a_small.png"
    previous_stat = changed.stat()
    Image.new("RGB", (4, 6), "yellow").save(changed)
    os.utime(changed, ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns + 1_000_000_000))
    call_count = len(provider.calls)
    changed_result = queue(session, base, graph)
    assert changed_result["outputs"]["dataset_status"]["text"] == ["saved", "saved"], changed_result
    calls = provider.calls[call_count:]
    assert len(calls) == 2, "Changing a source image must invalidate the loaded dataset and generated captions"
    assert [payload_image_markers(body) for _, body in calls] == [
        [((4, 6), (255, 255, 0))], [((7, 2), (0, 0, 255))],
    ]
    with Image.open(output / "dataset-results" / "a_small.png") as image:
        assert image.size == (4, 6) and image.getpixel((0, 0)) == (255, 255, 0)


def verify_successful_dataset(session, base, provider, scratch, project):
    """Run the documented status-filter graph, including a fully rejected batch."""
    inputs = scratch / "input" / "filter-fixtures"
    inputs.mkdir()
    fixtures = [("a.png", (4, 5), "red"), ("fixture-failure.png", (6, 7), "blue"),
                ("z.png", (8, 9), "green")]
    for name, size, color in fixtures:
        Image.new("RGB", size, color).save(inputs / name)
    graph = json.loads((project / "examples" / "dataset_successful.api.json").read_text())
    graph["connection"]["inputs"].update(
        provider="openai_compatible", base_url=f"http://127.0.0.1:{provider.server_port}/v1",
        model="fixture-model", api_key_env="AUTOCAPTION_SMOKE_UNUSED_KEY",
    )
    graph["dataset"]["inputs"]["folder"] = "filter-fixtures"
    graph["generate"]["inputs"]["prompt"] = ["dataset", 1]
    graph["save"]["inputs"]["folder"] = "filtered-results"
    call_count = len(provider.calls)
    result = queue(session, base, graph)
    calls = provider.calls[call_count:]
    assert len(calls) == 3 and all(path == "/v1/chat/completions" for path, _ in calls)
    assert [payload_image_markers(body) for _, body in calls] == [
        [(size, ImageColor.getrgb(color))] for _, size, color in fixtures
    ]
    statuses = [json.loads(item) for item in result["outputs"]["show_status"]["text"]]
    assert [(status["index"], status["ok"]) for status in statuses] == [(0, True), (1, False), (2, True)]
    assert result["outputs"]["show_saved"]["text"] == ["saved", "saved"]
    output = scratch / "output" / "filtered-results"
    assert {path.name for path in output.iterdir()} == {"a.png", "a.txt", "z.png", "z.txt"}
    for name, size, color in (fixtures[0], fixtures[2]):
        assert (output / name).with_suffix(".txt").read_text() == "fixture:" + name
        with Image.open(output / name) as image:
            assert image.size == size and image.getpixel((0, 0)) == ImageColor.getrgb(color)

    graph["generate"]["inputs"]["prompt"] = "fixture-failure.png"
    graph["save"]["inputs"]["folder"] = "all-rejected"
    call_count = len(provider.calls)
    result = queue(session, base, graph)
    assert len(provider.calls) - call_count == 3
    statuses = [json.loads(item) for item in result["outputs"]["show_status"]["text"]]
    assert [(status["index"], status["ok"]) for status in statuses] == [(0, False), (1, False), (2, False)]
    assert "show_saved" not in result["outputs"]
    assert not (scratch / "output" / "all-rejected").exists()


def main():
    """Exercise HTTP schema validation, the queue and V3 execution without inference."""
    project = Path(__file__).resolve().parents[1]
    comfy = Path(os.environ.get("COMFYUI_PATH", project.parent / "runtime" / "ComfyUI"))
    work = project / "work"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="comfy-smoke-", dir=work) as temporary:
        scratch = Path(temporary)
        user_dir = scratch / "user"
        user_dir.mkdir()
        (scratch / "input").mkdir()
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        command = [
            sys.executable, str(comfy / "main.py"), "--cpu", "--disable-api-nodes",
            "--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch",
            "--disable-all-custom-nodes", "--whitelist-custom-nodes", "ComfyUI-AutoCaption",
            "--user-directory", str(user_dir), "--output-directory", str(scratch / "output"),
            "--input-directory", str(scratch / "input"),
            "--temp-directory", str(scratch / "temp"),
        ]
        log_path = work / "comfy-smoke.log"
        provider = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
        provider.calls, provider.loads, provider.loaded = [], 0, None
        thread = threading.Thread(target=provider.serve_forever, daemon=True)
        thread.start()
        with log_path.open("w", encoding="utf-8") as log, requests.Session() as session:
            # These requests only address the child process on loopback.
            session.trust_env = False
            environment = os.environ.copy()
            environment.pop("AUTOCAPTION_SMOKE_UNUSED_KEY", None)
            environment["NO_PROXY"] = environment.get("NO_PROXY", "") + ",127.0.0.1,localhost"
            process = subprocess.Popen(command, cwd=comfy, env=environment, stdout=log, stderr=subprocess.STDOUT)
            base = f"http://127.0.0.1:{port}"
            try:
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError("ComfyUI exited during startup")
                    try:
                        response = session.get(base + "/object_info", timeout=2)
                        response.raise_for_status()
                        info = response.json()
                        break
                    except requests.ConnectionError:
                        time.sleep(0.25)
                else:
                    raise RuntimeError("ComfyUI did not become ready in 90 seconds")
                ours = {key: value for key, value in info.items() if key.startswith("AutoCaption")}
                # Published IDs are a workflow-compatibility contract, not a node-count target.
                published_ids = {"AutoCaption" + name for name in (
                    "ModelLoader", "GenerationSettings", "Inference", "UnloadModel",
                    "LoadDataset", "SaveDataset", "TextCondition", "JSONExtract", "TextList",
                    "ShardedTextEncoderLoader", "DrawAnnotations", "TextAdder", "TextJoiner",
                    "TextReplacer", "ShowText", "PrintText", "ListItemSelector", "MatchingIndices",
                    "BatchCreatorExpanding", "LMStudioCaptioner", "BatchCreator", "BatchCreatorLarge",
                    "ParseAnnotationText", "RenderAnnotations",
                )}
                assert not (published_ids - ours.keys()), f"Missing published nodes: {sorted(published_ids - ours.keys())}"
                prompt = {
                    "1": {"class_type": "AutoCaptionTextAdder", "inputs": {
                        "text": "cat", "prefix": "a ", "postfix": "!",
                    }},
                    "2": {"class_type": "AutoCaptionTextReplacer", "inputs": {
                        "text": ["1", 0], "find": "cat", "replace": "dog",
                    }},
                    "3": {"class_type": "AutoCaptionShowText", "inputs": {"text": ["2", 0]}},
                }
                result = queue(session, base, prompt)
                assert result["outputs"]["3"]["text"] == ["a dog!"], result
                verify_graphs(info, session, base, provider)
                verify_dataset(info, session, base, provider, scratch)
                verify_successful_dataset(session, base, provider, scratch, project)
                verify_refinement(info, session, base, provider)
                print(f"PASS: {len(ours)} registered nodes; caption/refinement, batching, discovery, lifecycle, dataset/cache, and successful-row filtering queues.")
            except BaseException:
                log.flush()
                print(log_path.read_text(encoding="utf-8")[-12000:], file=sys.stderr)
                raise
            finally:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                provider.shutdown()
                provider.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    main()
