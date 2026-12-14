"""Regression coverage for legacy captioning and cancellation."""

from types import SimpleNamespace

import pytest
import torch

from autocaption.nodes.legacy import lms


def test_legacy_nested_image_and_message_normalization():
    batch = torch.stack((torch.zeros(4, 4, 3), torch.ones(4, 4, 3)))
    images = lms.LMStudioCaptioner._normalize_images([[batch], (batch[:1],)])
    assert [tuple(image.shape) for image in images] == [(4, 4, 3)] * 3
    assert [float(image[0, 0, 0]) for image in images] == [0, 1, 0]
    assert lms.LMStudioCaptioner._normalize_messages(["a", (None, ["b"])]) == ["a", "b"]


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
