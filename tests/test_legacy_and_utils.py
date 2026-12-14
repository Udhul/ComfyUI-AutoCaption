"""Regression coverage for saved workflows and reusable list/text utilities."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from autocaption.nodes.legacy import lms
from autocaption.nodes.text_utils import ShowText, TextAdder, TextJoiner, TextReplacer
from autocaption.nodes.utils import BatchCreatorExpanding, ListItemSelector


def test_text_pipeline_preserves_order_and_nested_lists():
    original = ["cat", ["dog", None]]
    added = TextAdder.execute(original, ["a "], ["!"]).result[0]
    replaced = TextReplacer.execute(added, ["dog"], ["fox"]).result[0]
    assert replaced == ["a cat!", "a fox!"]
    assert TextJoiner.execute(replaced, ["\n"]).result == ("a cat!\na fox!",)
    assert ShowText.execute(replaced).ui == {"text": replaced}


@pytest.mark.parametrize("index,expected", [(-1, 2), (-2, 1), (0, 0), (99, 2), (-99, 2)])
def test_image_selection_keeps_nonempty_bhwc_dimension(index, expected):
    images = torch.arange(3, dtype=torch.float32).reshape(3, 1, 1, 1).expand(3, 2, 2, 3)
    selected = ListItemSelector.execute([images], [index]).result[0][0]
    assert selected.shape == (1, 2, 2, 3)
    assert torch.equal(selected, images[expected:expected + 1])


@pytest.mark.parametrize("empty", [[], [torch.empty(0, 2, 2, 3)]])
def test_selection_rejects_empty_inputs_clearly(empty):
    with pytest.raises(ValueError, match="empty"):
        ListItemSelector.execute(empty, [0])


def test_expanding_batch_uses_numeric_socket_order_and_flattens_lists():
    result = BatchCreatorExpanding.execute({"input10": ["ten"], "input2": ["two", "three"], "input0": ["zero"]})
    assert result.result[0] == ["zero", "two", "three", "ten"]
    with pytest.raises(ValueError, match="same type"):
        BatchCreatorExpanding.execute({"input0": "text", "input1": 12})


def test_legacy_nested_image_and_message_normalization():
    batch = torch.stack((torch.zeros(4, 4, 3), torch.ones(4, 4, 3)))
    images = lms.LMStudioCaptioner._normalize_images([[batch], (batch[:1],)])
    assert [tuple(image.shape) for image in images] == [(4, 4, 3)] * 3
    assert [float(image[0, 0, 0]) for image in images] == [0, 1, 0]
    assert lms.LMStudioCaptioner._normalize_messages(["a", (None, ["b"])]) == ["a", "b"]


def test_legacy_repeat_last_and_grouped_pairing():
    assert lms.LMStudioCaptioner._build_request_groups([1, 2, 3], ["a", "b"], "per_input") == [
        ("a", [1]), ("b", [2]), ("b", [3]),
    ]
    assert lms.LMStudioCaptioner._build_request_groups([1], ["a", "b"], "per_input") == [
        ("a", [1]), ("b", [1]),
    ]
    assert lms.LMStudioCaptioner._build_request_groups([1, 2], ["a", "b"], "grouped") == [
        ("a\n\nb", [1, 2]),
    ]


def test_legacy_validation_allows_linked_prompt_and_checks_widget_prompt():
    args = {"host": "localhost", "port": 1234, "model_name": "example [vlm]"}
    assert lms.LMStudioCaptioner.validate_inputs(message=None, input_types={"message": "STRING"}, **args) is True
    assert lms.LMStudioCaptioner.validate_inputs(message="", **args) is not True
    assert lms.LMStudioCaptioner.validate_inputs(message="caption", **args) is True


def test_legacy_clients_are_isolated_by_endpoint_and_closed(monkeypatch):
    clients = []

    class Client:
        def __init__(self, api_host):
            self.api_host = api_host
            self.closed = False
            clients.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(lms, "_LMS_CLIENTS", {})
    monkeypatch.setitem(sys.modules, "lmstudio", SimpleNamespace(Client=Client))
    first = lms.get_lms_client("localhost", 1234)
    assert first is lms.get_lms_client("localhost", 1234)
    assert first is not lms.get_lms_client("localhost", 1235)
    lms.cleanup_lms_client()
    assert len(clients) == 2 and all(client.closed for client in clients)
    replacement = lms.get_lms_client("localhost", 1234)
    assert replacement is not first and not replacement.closed
    lms.cleanup_lms_client()
    assert replacement.closed


def test_legacy_unload_never_loads_a_model(monkeypatch):
    unloaded = []
    monkeypatch.setattr(lms, "getproxies", lambda: {})
    monkeypatch.setattr(lms, "get_lms_client", lambda *_: SimpleNamespace(llm=SimpleNamespace(unload=unloaded.append)))
    lms.LMStudioCaptioner._unload_model("localhost", 1234, "model")
    assert unloaded == ["model"]


def test_legacy_cleanup_runs_after_request_completion_on_cancel(monkeypatch):
    events = []
    interrupted = False

    def post(*args, **kwargs):
        nonlocal interrupted
        events.append("request complete")
        interrupted = True
        return SimpleNamespace()

    def check_interrupt():
        if interrupted:
            raise lms.model_management.InterruptProcessingException()

    monkeypatch.setattr(lms, "save_config_settings", lambda *_: None)
    monkeypatch.setattr(lms.requests.Session, "post", staticmethod(post))
    monkeypatch.setattr(lms.model_management, "processing_interrupted", lambda: False)
    monkeypatch.setattr(lms.model_management, "throw_exception_if_processing_interrupted", check_interrupt)
    monkeypatch.setattr(lms.LMStudioCaptioner, "_unload_model", lambda *_: events.append("unload"))
    with pytest.raises(lms.model_management.InterruptProcessingException):
        lms.LMStudioCaptioner.execute(
            model_name=["example [vlm]"], message=["caption"], temperature=[0.7], seed=[0],
            host=["localhost"], port=[1234], unload_model=[True], offload_models=[False],
            inference_mode=["per_input"],
        )
    assert events == ["request complete", "unload"]


def test_legacy_schema_is_offline_and_preserves_saved_model_values(monkeypatch):
    def reject_network(*args, **kwargs):
        raise AssertionError("Schema construction must not contact a backend.")

    monkeypatch.setattr(lms.requests.Session, "request", reject_network)
    monkeypatch.setattr(lms, "get_lms_client", reject_network)
    schema = lms.LMStudioCaptioner.define_schema()
    assert schema.node_id == "AutoCaptionLMStudioCaptioner"
    assert schema.category == "autocaption/legacy"
    assert lms.LMStudioCaptioner.validate_inputs(
        model_name="saved-model [vlm]", message="caption", host="localhost", port=1234,
    ) is True


def test_legacy_reasoning_cleanup_preserves_literal_caption_tags():
    def caption(content, **message):
        return lms.LMStudioCaptioner._caption_text({"choices": [{"message": {"content": content, **message}}]})

    literal = "A sign reads <think>carefully</think> beside a door."
    assert caption(literal) == literal
    assert caption("<think>reason one</think>\n<think>reason two</think>\n" + literal) == literal
    assert caption(literal, reasoning_content="separate thinking") == literal
    with pytest.raises(RuntimeError, match="unfinished thinking"):
        caption("<think>truncated reasoning")


@pytest.mark.parametrize("data", [
    [], {"choices": [None]}, {"choices": [{"message": "not an object"}]},
    {"choices": [{"message": {"content": {"unexpected": "object"}}}]},
    {"choices": [{"message": {"content": "   "}}]},
    {"choices": [{"message": {"content": "refusal", "refusal": "declined"}}]},
    {"choices": [{"message": {"content": "tool input"}, "finish_reason": "tool_calls"}]},
])
def test_legacy_never_accepts_malformed_or_unfinished_content_as_caption(data):
    with pytest.raises(RuntimeError):
        lms.LMStudioCaptioner._caption_text(data)


@pytest.mark.parametrize("failure", ["timeout", "connection", 408, 500, 501, 502, 503, 504, 599, "invalid_json"])
def test_legacy_uncertain_server_completion_never_races_unload(monkeypatch, failure):
    events = []

    def post(*args, **kwargs):
        events.append("request")
        if failure == "timeout":
            raise lms.requests.Timeout("sensitive payload")
        if failure == "connection":
            raise lms.requests.ConnectionError("sensitive payload")
        response = lms.requests.Response()
        response.status_code = failure if isinstance(failure, int) else 200
        response._content = b"<html>sensitive payload</html>"
        return response

    monkeypatch.setattr(lms, "save_config_settings", lambda *_: None)
    monkeypatch.setattr(lms.requests.Session, "post", staticmethod(post))
    monkeypatch.setattr(lms.LMStudioCaptioner, "_unload_model", lambda *_: events.append("unload"))
    with pytest.raises(RuntimeError, match="completion is unknown") as exc:
        lms.LMStudioCaptioner.execute(
            model_name=["example [vlm]"], message=["caption", "second"], temperature=[0.7], seed=[0],
            host=["localhost"], port=[1234], unload_model=[True], offload_models=[False],
            inference_mode=["per_input"],
        )
    assert "sensitive payload" not in str(exc.value)
    assert events == ["request"]


@pytest.mark.parametrize("failure", ["bad_request", "empty_text", "tool_turn"])
def test_legacy_known_completed_errors_still_unload(monkeypatch, failure):
    events = []

    def post(*args, **kwargs):
        events.append("request")
        response = lms.requests.Response()
        response.status_code = 400 if failure == "bad_request" else 200
        choice = {"message": {"content": "" if failure == "empty_text" else "tool arguments"}}
        if failure == "tool_turn":
            choice["finish_reason"] = "tool_calls"
        response._content = json.dumps({"choices": [choice]}).encode()
        return response

    monkeypatch.setattr(lms, "save_config_settings", lambda *_: None)
    monkeypatch.setattr(lms.requests.Session, "post", staticmethod(post))
    monkeypatch.setattr(lms.LMStudioCaptioner, "_unload_model", lambda *_: events.append("unload"))
    with pytest.raises(RuntimeError):
        lms.LMStudioCaptioner.execute(
            model_name=["example [vlm]"], message=["caption"], temperature=[0.7], seed=[0],
            host=["localhost"], port=[1234], unload_model=[True], offload_models=[False],
            inference_mode=["per_input"],
        )
    assert events == ["request", "unload"]


def test_invalid_legacy_request_does_not_release_comfy_models(monkeypatch):
    events = []
    monkeypatch.setattr(lms, "save_config_settings", lambda *_: None)
    monkeypatch.setattr(lms.model_management, "unload_all_models", lambda: events.append("release"))
    with pytest.raises(RuntimeError, match="non-empty message"):
        lms.LMStudioCaptioner.execute(
            model_name=["example [vlm]"], message=[""], temperature=[0.7], seed=[0],
            host=["localhost"], port=[1234], unload_model=[True], offload_models=[True],
            inference_mode=["per_input"],
        )
    assert events == []


def test_legacy_successful_batch_keeps_order_and_unloads_once(monkeypatch):
    events = []

    def post(url, **kwargs):
        text = kwargs["json"]["messages"][0]["content"]
        events.append(("request", text))
        response = lms.requests.Response()
        response.status_code = 200
        response._content = json.dumps({"choices": [{"message": {"content": "<think>reason</think>caption:" + text}}]}).encode()
        return response

    monkeypatch.setattr(lms, "save_config_settings", lambda *_: None)
    monkeypatch.setattr(lms.requests.Session, "post", staticmethod(post))
    monkeypatch.setattr(lms.LMStudioCaptioner, "_unload_model", lambda host, port, name: events.append(("unload", name)))
    result = lms.LMStudioCaptioner.execute(
        model_name=["example [vlm]"], message=["first", "second"], temperature=[0.7], seed=[0],
        host=["localhost"], port=[1234], unload_model=[True], offload_models=[False],
        inference_mode=["per_input"],
    )
    assert result.result[0] == ["caption:first", "caption:second"]
    assert events == [("request", "first"), ("request", "second"), ("unload", "example")]
