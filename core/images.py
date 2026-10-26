"""ComfyUI image batches and provider-neutral data URLs."""

import base64
from io import BytesIO


def image_items(value):
    """Flatten ComfyUI lists and BHWC batches while keeping each image HWC."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [image for item in value for image in image_items(item)]
    if not hasattr(value, "ndim") or value.ndim not in (3, 4):
        raise ValueError("Images must be ComfyUI HWC images or BHWC batches.")
    if value.ndim == 4:
        return list(value.unbind(0))
    return [value]


def image_data_url(tensor):
    """Encode one HWC image to PNG, transferring only that image to CPU."""
    import torch
    from PIL import Image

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
