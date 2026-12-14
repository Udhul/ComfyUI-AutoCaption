"""Load image/caption pairs and save captions using standard ComfyUI values."""

import csv
import hashlib
import io as buffer_io
import json
import os
from pathlib import Path, PurePosixPath
import tempfile

import folder_paths
import numpy as np
from PIL import Image, ImageOps
import torch

from comfy.model_management import throw_exception_if_processing_interrupted
from comfy_api.latest import io
from comfy_execution.graph_utils import ExecutionBlocker


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
CAPTION_FORMATS = ["txt", "json", "csv"]


def _contained(root: Path, relative: str) -> Path:
    """Resolve a relative path within a Comfy directory, rejecting escapes."""
    if not isinstance(relative, str) or "\\" in relative or ":" in relative or "\x00" in relative:
        raise ValueError("Dataset paths must use relative names with forward slashes.")
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Dataset paths must stay inside the selected ComfyUI directory.")
    root = root.resolve()
    destination = (root / str(name)).resolve()
    if not destination.is_relative_to(root):
        raise ValueError("Dataset symlinks must stay inside the selected ComfyUI directory.")
    return destination


def _caption_extension(caption_format: str) -> str:
    """Validate the sidecar format supplied by a widget or linked input."""
    if caption_format not in CAPTION_FORMATS:
        raise ValueError("Caption format must be txt, json, or csv.")
    return "." + caption_format


def _files(folder: str, recursive: bool, caption_format: str, skip_captioned: bool):
    """Return deterministic image/sidecar pairs beneath ComfyUI's input root."""
    root = _contained(Path(folder_paths.get_input_directory()), folder)
    if not root.is_dir():
        raise ValueError(f"Dataset input folder does not exist: {folder or '.'}")
    extension = _caption_extension(caption_format)
    candidates = root.rglob("*") if recursive else root.glob("*")
    paths = []
    for path in candidates:
        throw_exception_if_processing_interrupted()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(path)
    paths.sort(key=lambda path: (path.relative_to(root).as_posix().casefold(), path.as_posix()))
    pairs = []
    for path in paths:
        throw_exception_if_processing_interrupted()
        name = path.relative_to(root).as_posix()
        image = _contained(root, name)
        caption = _contained(root, str(PurePosixPath(name).with_suffix(extension)))
        if not skip_captioned or not caption.exists():
            pairs.append((name, image, caption))
    return pairs


def _read_caption(path: Path, caption_format: str) -> str:
    """Read UTF-8 text, a JSON caption field/string, or one CSV caption row."""
    if not path.exists():
        return ""
    try:
        text = path.read_text(encoding="utf-8-sig")
        if caption_format == "txt":
            return text
        if caption_format == "json":
            data = json.loads(text)
            caption = data.get("caption") if isinstance(data, dict) else data
        else:
            rows = list(csv.DictReader(buffer_io.StringIO(text)))
            caption = rows[0].get("caption") if len(rows) == 1 else None
        if not isinstance(caption, str):
            raise ValueError("expected one string caption")
        return caption
    except (OSError, ValueError, csv.Error) as exc:
        raise ValueError(f"Cannot read caption {path.name}: {exc}") from exc


def _caption_bytes(caption: str, caption_format: str) -> bytes:
    """Encode one caption in the documented sidecar format."""
    if caption_format == "json":
        return (json.dumps({"caption": caption}, ensure_ascii=False) + "\n").encode("utf-8")
    if caption_format == "csv":
        output = buffer_io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["caption"])
        writer.writerow([caption])
        return output.getvalue().encode("utf-8")
    return caption.encode("utf-8")


def _scalar(value, name):
    """Require one common policy instead of silently discarding linked values."""
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"Dataset {name} requires one value per node.")
        return value[0]
    return value


def _strings(value) -> list[str]:
    """Flatten string lists without silently converting other value types."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _strings(item)]
    raise ValueError("Dataset filenames and captions must be strings.")


def _images(value) -> list[torch.Tensor]:
    """Flatten IMAGE batches into individual BHWC tensors in input order."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [image for item in value for image in _images(item)]
    if not isinstance(value, torch.Tensor) or value.ndim != 4 or value.shape[-1] not in (1, 3, 4):
        raise ValueError("Dataset images must be ComfyUI IMAGE tensors (B, H, W, C).")
    if not value.shape[1] or not value.shape[2]:
        raise ValueError("Dataset images must have nonempty height and width.")
    if not value.is_floating_point():
        raise ValueError("Dataset images must contain finite floating-point pixels.")
    images = []
    for index in range(value.shape[0]):
        throw_exception_if_processing_interrupted()
        image = value[index:index + 1]
        if not torch.isfinite(image).all():
            raise ValueError("Dataset images must contain finite floating-point pixels.")
        images.append(image)
    return images


def _atomic_write(root: Path, path: Path, data: bytes, overwrite: bool) -> bool:
    """Write a complete file atomically; never replace an existing file by default."""
    path = _contained(root, path.relative_to(root).as_posix())
    path.parent.mkdir(parents=True, exist_ok=True)
    path = _contained(root, path.relative_to(root).as_posix())
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".autocaption-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError:
                return False
        return True
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class LoadDataset(io.ComfyNode):
    """Load ordered pages from one dataset without resizing differently sized images."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Expose an input-root folder and aligned standard image/string lists."""
        return io.Schema(
            node_id="AutoCaptionLoadDataset",
            display_name="Load Dataset",
            category="autocaption/dataset",
            description="Load image/caption pairs from one ComfyUI/input folder. Page indices can be a list; empty pages are skipped. Images retain their dimensions; lists share the same order.",
            inputs=[
                io.String.Input("folder", default="", tooltip="Relative to ComfyUI/input; empty selects the input root."),
                io.Boolean.Input("recursive", default=False),
                io.Combo.Input("caption_format", options=CAPTION_FORMATS, default="txt"),
                io.Boolean.Input("skip_captioned", default=False, tooltip="Skip images with an existing matching sidecar, including empty sidecars."),
                io.Int.Input("batch_size", default=32, min=1, max=100000),
                io.Int.Input("batch_index", default=0, min=0, max=1000000, control_after_generate=True,
                             tooltip="Zero-based page or linked page-index list. Choose increment after generation to advance pages on repeated queue runs."),
            ],
            outputs=[
                io.Image.Output("images", is_output_list=True),
                io.String.Output("filenames", is_output_list=True),
                io.String.Output("captions", is_output_list=True),
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, folder="", recursive=False, caption_format="txt", skip_captioned=False, batch_size=32, batch_index=0) -> io.NodeOutput:
        """Combine pages before blocking, so an empty page cannot hide valid siblings."""
        folder, recursive, caption_format, skip_captioned, batch_size = [
            _scalar(value, name) for name, value in (
                ("folder", folder), ("recursive", recursive), ("caption_format", caption_format),
                ("skip_captioned", skip_captioned), ("batch_size", batch_size),
            )
        ]
        if not isinstance(recursive, bool) or not isinstance(skip_captioned, bool):
            raise ValueError("Dataset recursive and skip_captioned controls must be booleans.")
        indexes = batch_index if isinstance(batch_index, (list, tuple)) else [batch_index]
        if (not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1
                or any(not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in indexes)):
            raise ValueError("Dataset batch size must be positive and batch index must be nonnegative.")
        if not indexes:
            return io.NodeOutput(*([ExecutionBlocker(None)] for _ in range(3)))
        pairs = _files(folder, recursive, caption_format, skip_captioned)
        images, filenames, captions = [], [], []
        selected = (pair for index in indexes for pair in pairs[index * batch_size:(index + 1) * batch_size])
        for name, path, caption_path in selected:
            throw_exception_if_processing_interrupted()
            try:
                with Image.open(path) as image:
                    rgb = ImageOps.exif_transpose(image).convert("RGB")
                    array = np.asarray(rgb, dtype=np.float32) / 255.0
                tensor = torch.from_numpy(array).unsqueeze(0)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Cannot load dataset image {name}: {exc}") from exc
            images.append(tensor)
            filenames.append(name)
            captions.append(_read_caption(caption_path, caption_format))
        if not filenames:
            return io.NodeOutput(*([ExecutionBlocker(None)] for _ in range(3)))
        return io.NodeOutput(images, filenames, captions)

    @classmethod
    def fingerprint_inputs(cls, folder="", recursive=False, caption_format="txt", skip_captioned=False, batch_size=32, batch_index=0):
        """Invalidate ComfyUI's cache when source membership or file metadata changes."""
        folder, recursive, caption_format = [_scalar(value, name) for name, value in
                                             (("folder", folder), ("recursive", recursive), ("caption_format", caption_format))]
        # ComfyUI fingerprints linked inputs before their values are available.
        if folder is None or recursive is None or caption_format is None:
            return float("nan")
        records = []
        for name, image, caption in _files(folder, recursive, caption_format, False):
            throw_exception_if_processing_interrupted()
            metadata = []
            for path in (image, caption):
                stat = path.stat() if path.exists() else None
                metadata.append((stat.st_size, stat.st_mtime_ns) if stat else None)
            records.append((name, metadata))
        return hashlib.sha256(json.dumps(records).encode()).hexdigest()


class SaveDataset(io.ComfyNode):
    """Save aligned captions and optional images beneath ComfyUI's output root."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        """Expose caption sidecars, optional PNG export, and per-item save status."""
        return io.Schema(
            node_id="AutoCaptionSaveDataset",
            display_name="Save Dataset",
            category="autocaption/dataset",
            description="Save matched captions and optional PNG images in ComfyUI/output. Counts must match; existing pairs are skipped unless overwrite is enabled.",
            inputs=[
                io.String.Input("filenames", force_input=True),
                io.String.Input("captions", force_input=True),
                io.String.Input("folder", default="captions", tooltip="Relative to ComfyUI/output; empty selects the output root."),
                io.Combo.Input("caption_format", options=CAPTION_FORMATS, default="txt"),
                io.Boolean.Input("overwrite", default=False),
                io.Image.Input("images", optional=True, tooltip="Optional images are saved as PNG using each filename's stem."),
            ],
            outputs=[
                io.String.Output("caption_paths", is_output_list=True),
                io.String.Output("status", is_output_list=True),
            ],
            is_input_list=True,
            is_output_node=True,
        )

    @classmethod
    def execute(cls, filenames, captions, folder="captions", caption_format="txt", overwrite=False, images=None) -> io.NodeOutput:
        """Validate the entire pairing before writing individual files atomically."""
        folder, caption_format, overwrite = [_scalar(value, name) for name, value in
                                             (("folder", folder), ("caption_format", caption_format), ("overwrite", overwrite))]
        if not isinstance(overwrite, bool):
            raise ValueError("Dataset overwrite must be a boolean.")
        names, texts, image_items = _strings(filenames), _strings(captions), _images(images)
        if len(names) != len(texts) or (images is not None and len(names) != len(image_items)):
            raise ValueError("Dataset filenames, captions, and connected images must have exactly matching counts.")
        if not names:
            return io.NodeOutput(*([ExecutionBlocker(None)] for _ in range(2)))
        root = _contained(Path(folder_paths.get_output_directory()), folder)
        extension = _caption_extension(caption_format)
        try:
            caption_data = [_caption_bytes(text, caption_format) for text in texts]
        except UnicodeEncodeError:
            raise ValueError("Dataset captions must contain valid UTF-8 text.") from None
        destinations, seen = [], set()
        for name in names:
            throw_exception_if_processing_interrupted()
            if not name or PurePosixPath(name).name in ("", ".", ".."):
                raise ValueError("Dataset filenames must contain a file name.")
            source = _contained(root, name)
            caption_path = _contained(root, source.relative_to(root).with_suffix(extension).as_posix())
            image_path = _contained(root, source.relative_to(root).with_suffix(".png").as_posix()) if image_items else None
            for path in (caption_path, image_path):
                if path is not None:
                    if path in seen:
                        raise ValueError("Dataset names produce duplicate output paths; use unique image stems.")
                    if path.is_dir():
                        raise ValueError("A dataset output file path is already a directory; choose a different name.")
                    seen.add(path)
            destinations.append((caption_path, image_path))

        output_root = Path(folder_paths.get_output_directory()).resolve()
        for path in seen:
            for parent in path.parents:
                if parent in seen or (parent.exists() and not parent.is_dir()):
                    raise ValueError("Dataset output paths conflict: a file cannot also be an output directory.")
                if parent == output_root:
                    break

        saved_paths, statuses = [], []
        for index, (caption_path, image_path) in enumerate(destinations):
            throw_exception_if_processing_interrupted()
            saved_paths.append(caption_path.relative_to(output_root).as_posix())
            if not overwrite and (caption_path.exists() or (image_path is not None and image_path.exists())):
                statuses.append("skipped: existing file")
                continue
            if image_path is not None:
                array = (image_items[index][0].detach().to(device="cpu", dtype=torch.float32).clamp(0, 1).numpy() * 255).round().astype(np.uint8)
                if array.shape[-1] == 1:
                    array = array[:, :, 0]
                encoded = buffer_io.BytesIO()
                Image.fromarray(array).save(encoded, format="PNG")
                if not _atomic_write(root, image_path, encoded.getvalue(), overwrite):
                    statuses.append("skipped: existing image")
                    continue
            written = _atomic_write(root, caption_path, caption_data[index], overwrite)
            statuses.append("saved" if written else "skipped: existing caption")
        return io.NodeOutput(saved_paths, statuses)

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        """Recheck output files whenever the save node is queued."""
        return float("nan")
