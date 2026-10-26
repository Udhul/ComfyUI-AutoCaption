"""Dataset pairing, portable sidecar formats, and safe filesystem writes."""

import csv
import io
import json
import os

import pytest
from PIL import Image
import torch

from autocaption.nodes import dataset
from comfy_execution.graph_utils import ExecutionBlocker


@pytest.fixture
def directories(tmp_path, monkeypatch):
    input_dir, output_dir = tmp_path / "input", tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()
    monkeypatch.setattr(dataset.folder_paths, "get_input_directory", lambda: str(input_dir))
    monkeypatch.setattr(dataset.folder_paths, "get_output_directory", lambda: str(output_dir))
    return input_dir, output_dir


def image(path, size=(5, 3)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size).save(path)


def test_load_keeps_sizes_and_aligned_order(directories):
    input_dir, _ = directories
    Image.new("RGBA", (9, 4), (255, 128, 0, 0)).save(input_dir / "b.png")
    Image.new("L", (5, 3), 64).save(input_dir / "a.png")
    image(input_dir / "nested" / "c.jpg")
    (input_dir / "b.txt").write_text("caption b", encoding="utf-8")
    images, names, captions = dataset.LoadDataset.execute(recursive=True).result
    assert names == ["a.png", "b.png", "nested/c.jpg"]
    assert captions == ["", "caption b", ""]
    assert [tuple(item.shape) for item in images] == [(1, 3, 5, 3), (1, 4, 9, 3), (1, 3, 5, 3)]
    assert all(item.dtype == torch.float32 for item in images)
    torch.testing.assert_close(images[0], torch.full((1, 3, 5, 3), 64 / 255))
    torch.testing.assert_close(images[1][0, 0, 0], torch.tensor([1, 128 / 255, 0]))


def test_skip_captioned_and_page_past_end(directories):
    input_dir, _ = directories
    for name in ("a", "b", "c"):
        image(input_dir / f"{name}.png")
    (input_dir / "a.txt").write_text("", encoding="utf-8")
    assert dataset.LoadDataset.execute(skip_captioned=True, batch_size=1, batch_index=1).result[1] == ["c.png"]
    assert all(isinstance(output[0], ExecutionBlocker) and output[0].message is None
               for output in dataset.LoadDataset.execute(batch_size=5, batch_index=1).result)


@pytest.mark.parametrize("caption_format,external_sidecar", [
    ("txt", "external\ncaption"),
    ("json", '{"caption":"external\\ncaption","source":"manual"}'),
    ("csv", 'caption,source\r\n"external\ncaption",manual\r\n'),
])
def test_sidecars_interoperate_with_external_formats(directories, caption_format, external_sidecar):
    input_dir, output_dir = directories
    caption = 'A "quoted", multiline\ncaption — 한글'
    pixels = torch.full((1, 3, 5, 3), 0.25)
    paths, status = dataset.SaveDataset.execute(
        filenames=["nested/sample.jpg"], captions=[caption], folder=[""],
        caption_format=[caption_format], overwrite=[False], images=[pixels],
    ).result
    assert paths == [f"nested/sample.{caption_format}"]
    assert status == ["saved"]
    saved = (output_dir / paths[0]).read_text(encoding="utf-8")
    if caption_format == "json":
        assert json.loads(saved) == {"caption": caption}
    elif caption_format == "csv":
        assert list(csv.reader(io.StringIO(saved))) == [["caption"], [caption]]
    else:
        assert saved == caption
    image_path = output_dir / "nested" / "sample.png"
    with Image.open(image_path) as exported:
        assert exported.size == (5, 3)
        assert exported.getpixel((0, 0)) == (64, 64, 64)
    (input_dir / "nested").mkdir()
    (input_dir / "nested" / "sample.png").write_bytes(image_path.read_bytes())
    # An independently authored sidecar prevents matching writer/reader bugs
    # from making a round-trip test pass with an incompatible file format.
    (input_dir / paths[0]).write_text(external_sidecar, encoding="utf-8-sig")
    assert dataset.LoadDataset.execute(recursive=True, caption_format=caption_format).result[2] == ["external\ncaption"]
    assert not list(output_dir.rglob(".autocaption-*"))


def test_json_string_caption_is_accepted(directories):
    input_dir, _ = directories
    image(input_dir / "a.png")
    (input_dir / "a.json").write_text(json.dumps("simple"), encoding="utf-8")
    assert dataset.LoadDataset.execute(caption_format="json").result[2] == ["simple"]


def test_save_rejects_mismatched_counts_before_writing(directories):
    _, output_dir = directories
    with pytest.raises(ValueError, match="matching counts"):
        dataset.SaveDataset.execute(["a.png", "b.png"], ["only one"])
    with pytest.raises(ValueError, match="matching counts"):
        dataset.SaveDataset.execute(["a.png"], ["caption"], images=torch.zeros(2, 3, 5, 3))
    assert list(output_dir.iterdir()) == []


def test_batched_images_are_paired_individually(directories):
    _, output_dir = directories
    pixels = torch.stack([torch.zeros(3, 5, 3), torch.ones(3, 5, 3)])
    dataset.SaveDataset.execute(["a.jpg", "b.jpg"], ["black", "white"], folder="", images=[pixels])
    assert Image.open(output_dir / "a.png").getpixel((0, 0)) == (0, 0, 0)
    assert Image.open(output_dir / "b.png").getpixel((0, 0)) == (255, 255, 255)
    assert (output_dir / "a.txt").read_text() == "black"
    assert (output_dir / "b.txt").read_text() == "white"


def test_no_overwrite_skips_entire_pair(directories):
    _, output_dir = directories
    (output_dir / "a.txt").write_text("existing", encoding="utf-8")
    _, status = dataset.SaveDataset.execute(["a.jpg"], ["replacement"], folder="", images=torch.zeros(1, 3, 5, 3)).result
    assert status == ["skipped: existing file"]
    assert (output_dir / "a.txt").read_text() == "existing"
    assert not (output_dir / "a.png").exists()
    dataset.SaveDataset.execute(["a.jpg"], ["replacement"], folder="", overwrite=True)
    assert (output_dir / "a.txt").read_text() == "replacement"


@pytest.mark.parametrize("path", ["../escape", "/absolute", "sub/../../escape", "C:\\escape", "sub\\escape"])
def test_input_and_output_paths_reject_escapes(directories, path):
    with pytest.raises(ValueError, match="Dataset paths"):
        dataset.LoadDataset.execute(folder=path)
    with pytest.raises(ValueError, match="Dataset paths"):
        dataset.SaveDataset.execute([path], ["caption"])


def test_symlink_escapes_are_rejected(directories, tmp_path):
    input_dir, output_dir = directories
    outside = tmp_path / "outside"
    outside.mkdir()
    image(outside / "a.png")
    (input_dir / "a.png").symlink_to(outside / "a.png")
    with pytest.raises(ValueError, match="symlinks"):
        dataset.LoadDataset.execute()
    (output_dir / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        dataset.SaveDataset.execute(["escape/a.png"], ["caption"], folder="")
    assert not (outside / "a.txt").exists()


def test_caption_symlink_escape_is_rejected(directories, tmp_path):
    input_dir, _ = directories
    image(input_dir / "a.png")
    outside = tmp_path / "outside.txt"
    outside.write_text("external", encoding="utf-8")
    (input_dir / "a.txt").symlink_to(outside)
    with pytest.raises(ValueError, match="symlinks"):
        dataset.LoadDataset.execute()


def test_duplicate_stems_are_rejected_before_writing(directories):
    _, output_dir = directories
    with pytest.raises(ValueError, match="duplicate output paths"):
        dataset.SaveDataset.execute(["a.png", "a.jpg"], ["first", "second"])
    assert list(output_dir.iterdir()) == []


@pytest.mark.parametrize("invalid", [torch.zeros(1, 0, 5, 3), torch.full((1, 3, 5, 3), float("nan")), torch.zeros(1, 3, 5, 3, dtype=torch.int64)])
def test_all_images_are_validated_before_writing(directories, invalid):
    _, output_dir = directories
    with pytest.raises(ValueError, match="Dataset images"):
        dataset.SaveDataset.execute(["a.png", "b.png"], ["first", "second"], images=[torch.zeros(1, 3, 5, 3), invalid])
    assert list(output_dir.iterdir()) == []


def test_bfloat16_images_export(directories):
    _, output_dir = directories
    dataset.SaveDataset.execute(["a.png"], ["caption"], folder="", images=torch.ones(1, 3, 5, 3, dtype=torch.bfloat16))
    assert Image.open(output_dir / "a.png").getpixel((0, 0)) == (255, 255, 255)


def test_all_captions_are_encodable_before_writing(directories):
    _, output_dir = directories
    with pytest.raises(ValueError, match="UTF-8"):
        dataset.SaveDataset.execute(["a.png", "b.png"], ["first", "\ud800"])
    assert list(output_dir.iterdir()) == []


def test_output_directories_cannot_replace_files(directories):
    _, output_dir = directories
    (output_dir / "b.txt").mkdir()
    with pytest.raises(ValueError, match="already a directory"):
        dataset.SaveDataset.execute(["a.png", "b.png"], ["first", "second"], folder="", overwrite=True)
    assert not (output_dir / "a.txt").exists()


def test_file_changes_invalidate_cache(directories):
    input_dir, _ = directories
    image(input_dir / "a.png")
    first = dataset.LoadDataset.fingerprint_inputs()
    caption = input_dir / "a.txt"
    caption.write_text("hello", encoding="utf-8")
    second = dataset.LoadDataset.fingerprint_inputs()
    assert first != second
    old = caption.stat()
    caption.write_text("world", encoding="utf-8")
    os.utime(caption, ns=(old.st_atime_ns, old.st_mtime_ns + 1))
    third = dataset.LoadDataset.fingerprint_inputs()
    assert second != third
    image(input_dir / "b.png")
    fourth = dataset.LoadDataset.fingerprint_inputs()
    assert third != fourth
    (input_dir / "a.png").unlink()
    assert fourth != dataset.LoadDataset.fingerprint_inputs()


def test_invalid_sidecar_has_actionable_error(directories):
    input_dir, _ = directories
    image(input_dir / "a.png")
    (input_dir / "a.json").write_text('{"caption": 7}', encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot read caption a.json"):
        dataset.LoadDataset.execute(caption_format="json")


def test_nodes_use_standard_types_and_lists():
    loader, saver = dataset.LoadDataset.define_schema(), dataset.SaveDataset.define_schema()
    assert loader.node_id == "AutoCaptionLoadDataset"
    assert len(loader.outputs) == 3
    assert all(output.is_output_list for output in loader.outputs)
    assert saver.is_input_list and saver.is_output_node
    assert dataset.SaveDataset.fingerprint_inputs() != dataset.SaveDataset.fingerprint_inputs()


async def test_page_list_skips_empty_pages_without_blocking_valid_items(directories):
    import execution
    import nodes as comfy_nodes

    input_dir, _ = directories
    for name in ("a", "b", "c"):
        image(input_dir / f"{name}.png")
        (input_dir / f"{name}.txt").write_text(name, encoding="utf-8")
    returns = await execution._async_map_node_over_list(
        "test", "dataset", dataset.LoadDataset,
        {"folder": [""], "batch_size": [2], "batch_index": [3, 1, 0]}, "execute",
    )
    outputs, _, _ = execution.get_output_from_returns(returns, dataset.LoadDataset)
    assert outputs[1] == ["c.png", "a.png", "b.png"]
    assert len(outputs[0]) == len(outputs[1]) == len(outputs[2]) == 3

    class Clip:
        seen = []

        def tokenize(self, text):
            self.seen.append(text)
            return {"text": text}

        def encode_from_tokens_scheduled(self, tokens):
            return [[torch.zeros(1, 1, 1), {"text": tokens["text"]}]]

    clip = Clip()
    await execution._async_map_node_over_list(
        "test", "encode", comfy_nodes.CLIPTextEncode(),
        {"clip": [clip], "text": outputs[2]}, "encode",
    )
    assert clip.seen == ["c", "a", "b"]


@pytest.mark.parametrize("policy", ["folder", "recursive", "caption_format", "skip_captioned", "batch_size"])
def test_loader_rejects_multiple_common_policies(directories, policy):
    with pytest.raises(ValueError, match=f"Dataset {policy} requires one value"):
        dataset.LoadDataset.execute(**{policy: [1, 2]})


@pytest.mark.parametrize("policy", ["folder", "caption_format", "overwrite"])
def test_saver_rejects_multiple_policies_before_writing(directories, policy):
    _, output_dir = directories
    with pytest.raises(ValueError, match=f"Dataset {policy} requires one value"):
        dataset.SaveDataset.execute(["a.png"], ["caption"], **{policy: [1, 2]})
    assert not list(output_dir.iterdir())


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_saver_rejects_nonboolean_overwrite_before_filesystem_work(directories, monkeypatch, value):
    _, output_dir = directories
    existing = output_dir / "existing.txt"
    existing.write_text("keep", encoding="utf-8")

    def reject_filesystem_access():
        pytest.fail("Invalid overwrite must fail before resolving output paths.")

    monkeypatch.setattr(dataset.folder_paths, "get_output_directory", reject_filesystem_access)
    with pytest.raises(ValueError, match="overwrite must be a boolean"):
        dataset.SaveDataset.execute(["existing.png", "new.png"], ["replace", "new"],
                                    folder="", overwrite=[value])
    assert existing.read_text() == "keep"
    assert list(output_dir.iterdir()) == [existing]


@pytest.mark.parametrize("policy", ["recursive", "skip_captioned"])
def test_loader_rejects_nonboolean_controls_before_scanning(directories, monkeypatch, policy):
    def reject_scan(*args):
        pytest.fail("Invalid dataset controls must fail before scanning source files.")

    monkeypatch.setattr(dataset, "_files", reject_scan)
    with pytest.raises(ValueError, match="must be booleans"):
        dataset.LoadDataset.execute(**{policy: ["false"]})


def test_planned_file_cannot_be_another_output_directory(directories):
    _, output_dir = directories
    with pytest.raises(ValueError, match="file cannot also be an output directory"):
        dataset.SaveDataset.execute(["a.png", "a.txt/b.png"], ["first", "second"], folder="")
    assert not list(output_dir.iterdir())


def test_existing_parent_file_fails_before_any_output_is_written(directories):
    _, output_dir = directories
    (output_dir / "parent").write_text("existing", encoding="utf-8")
    with pytest.raises(ValueError, match="file cannot also be an output directory"):
        dataset.SaveDataset.execute(["a.png", "parent/b.png"], ["first", "second"], folder="")
    assert not (output_dir / "a.txt").exists()
    assert (output_dir / "parent").read_text() == "existing"


def test_image_validation_is_interruptible_before_writing(directories, monkeypatch):
    from comfy.model_management import InterruptProcessingException

    _, output_dir = directories
    checks = 0

    def interrupt():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise InterruptProcessingException()

    monkeypatch.setattr(dataset, "throw_exception_if_processing_interrupted", interrupt)
    with pytest.raises(InterruptProcessingException):
        dataset.SaveDataset.execute(["a.png", "b.png"], ["first", "second"],
                                    images=torch.zeros(2, 3, 5, 3))
    assert not list(output_dir.iterdir())


def test_empty_page_selection_and_empty_save_silently_block(directories):
    for result in (dataset.LoadDataset.execute(batch_index=[]), dataset.SaveDataset.execute([], [])):
        assert all(isinstance(output[0], ExecutionBlocker) and output[0].message is None for output in result.result)


def test_fingerprint_accepts_framework_lists_and_unknown_linked_inputs(directories):
    input_dir, _ = directories
    image(input_dir / "a.png")
    assert dataset.LoadDataset.fingerprint_inputs() == dataset.LoadDataset.fingerprint_inputs(
        folder=[""], recursive=[False], caption_format=["txt"], batch_index=[1, 0],
    )
    unknown = dataset.LoadDataset.fingerprint_inputs(folder=(None,))
    assert unknown != unknown
