"""ComfyUI image batches and provider-neutral data URLs."""

import base64
from io import BytesIO


def image_batches(value):
    """Keep each BHWC tensor as a reference group, including empty groups."""
    import torch

    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [batch for item in value for batch in image_batches(item)]
    if not isinstance(value, torch.Tensor) or value.ndim not in (3, 4):
        raise ValueError("Images must be ComfyUI HWC images or BHWC batches.")
    return [list(value.unbind(0))] if value.ndim == 4 else [[value]]


def image_items(value):
    """Flatten ComfyUI lists and BHWC batches while keeping each image HWC."""
    return [image for batch in image_batches(value) for image in batch]


def image_data_url(tensor):
    """Encode one HWC image to PNG, transferring only that image to CPU."""
    import torch
    from PIL import Image

    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3 or not tensor.is_floating_point():
        raise ValueError("Images must be floating-point ComfyUI HWC tensors.")
    if tensor.shape[-1] not in (1, 3, 4) or not tensor.shape[0] or not tensor.shape[1]:
        raise ValueError("Images must have nonempty height/width and 1, 3, or 4 channels.")
    pixels = tensor.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(pixels).all():
        raise ValueError("Image contains NaN or infinity.")
    pixels = (pixels.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
    if pixels.shape[-1] == 1:
        pixels = pixels[..., 0]
    image = Image.fromarray(pixels).convert("RGB")
    with BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
