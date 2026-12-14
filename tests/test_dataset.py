"""Dataset pairing, portable sidecar formats, and safe filesystem writes."""

import os

import pytest
from PIL import Image
import torch

from autocaption.nodes import dataset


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


def test_save_rejects_mismatched_counts_before_writing(directories):
    _, output_dir = directories
    with pytest.raises(ValueError, match="matching counts"):
        dataset.SaveDataset.execute(["a.png", "b.png"], ["only one"])
    with pytest.raises(ValueError, match="matching counts"):
        dataset.SaveDataset.execute(["a.png"], ["caption"], images=torch.zeros(2, 3, 5, 3))
    assert list(output_dir.iterdir()) == []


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


def test_symlink_escapes_are_rejected(directories, tmp_path, symlink):
    input_dir, output_dir = directories
    outside = tmp_path / "outside"
    outside.mkdir()
    image(outside / "a.png")
    symlink(input_dir / "a.png", outside / "a.png")
    with pytest.raises(ValueError, match="symlinks"):
        dataset.LoadDataset.execute()
    symlink(output_dir / "escape", outside)
    with pytest.raises(ValueError, match="symlinks"):
        dataset.SaveDataset.execute(["escape/a.png"], ["caption"], folder="")
    assert not (outside / "a.txt").exists()


def test_caption_symlink_escape_is_rejected(directories, tmp_path, symlink):
    input_dir, _ = directories
    image(input_dir / "a.png")
    outside = tmp_path / "outside.txt"
    outside.write_text("external", encoding="utf-8")
    symlink(input_dir / "a.txt", outside)
    with pytest.raises(ValueError, match="symlinks"):
        dataset.LoadDataset.execute()


@pytest.mark.parametrize("invalid", [torch.zeros(1, 0, 5, 3), torch.full((1, 3, 5, 3), float("nan")), torch.zeros(1, 3, 5, 3, dtype=torch.int64)])
def test_all_images_are_validated_before_writing(directories, invalid):
    _, output_dir = directories
    with pytest.raises(ValueError, match="Dataset images"):
        dataset.SaveDataset.execute(["a.png", "b.png"], ["first", "second"], images=[torch.zeros(1, 3, 5, 3), invalid])
    assert list(output_dir.iterdir()) == []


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
    os.utime(caption, ns=(old.st_atime_ns, old.st_mtime_ns + 1_000_000_000))
    third = dataset.LoadDataset.fingerprint_inputs()
    assert second != third
    image(input_dir / "b.png")
    fourth = dataset.LoadDataset.fingerprint_inputs()
    assert third != fourth
    (input_dir / "a.png").unlink()
    assert fourth != dataset.LoadDataset.fingerprint_inputs()


def test_planned_file_cannot_be_another_output_directory(directories):
    _, output_dir = directories
    with pytest.raises(ValueError, match="file cannot also be an output directory"):
        dataset.SaveDataset.execute(["a.png", "a.txt/b.png"], ["first", "second"], folder="")
    assert not list(output_dir.iterdir())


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
