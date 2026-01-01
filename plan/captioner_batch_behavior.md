# LMStudio Captioner Batch Behavior

This document defines how the LMStudio captioner pairs text and image inputs across batching scenarios.
It is the source of truth for expected behavior and should be updated before changing node logic.

## Definitions

- **Images**: the normalized list of input images (`images`).
- **Messages**: the normalized list of text prompts (`messages`).
- **Image count (I)**: `len(images)`.
- **Message count (M)**: `len(messages)`.
- **Inference modes**:
  - **per_input**: run one inference per paired item.
  - **grouped**: run a single inference with all images in one request.

## Normalization Rules

1. A single image is normalized to a list of length 1.
2. A 4D image tensor (batch) is split into a list of 3D images.
3. A single text prompt is normalized to a list of length 1.
4. Nested lists are flattened so the final output is a list of strings/images.

## Grouped Mode Behavior

Grouped mode always produces **one** inference request (1 output):

| Scenario | Resulting text | Resulting images |
| --- | --- | --- |
| I = 0, M = 0 | invalid (error) | none |
| I = 0, M > 0 | concatenated messages (joined by `\\n\\n`) | none |
| I > 0, M = 0 | invalid (error) | all images |
| I > 0, M > 0 | concatenated messages (joined by `\\n\\n`) | all images |

**Notes**
- If there are multiple text prompts, they are concatenated with a blank line separator.
- If no non-empty text is provided, validation fails.

## Per-Input Mode Behavior

Per-input mode creates **N** requests where `N = max(I, M, 1)`.

### Pairing Rules

- If both images and messages are provided:
  - Pair by index.
  - When one list is shorter, its **last element is repeated** to match the longer list.
- If only images are provided:
  - Use an empty text prompt for each image (not recommended, validation may reject empty prompts).
- If only messages are provided:
  - Use text-only requests for each message (no images).

### Examples

| I | M | Result |
| --- | --- | --- |
| 1 | 1 | 1 inference: (image1, text1) |
| 2 | 1 | 2 inferences: (image1, text1), (image2, text1) |
| 1 | 2 | 2 inferences: (image1, text1), (image1, text2) |
| 2 | 2 | 2 inferences: (image1, text1), (image2, text2) |
| 3 | 2 | 3 inferences: (image1, text1), (image2, text2), (image3, text2) |
| 2 | 3 | 3 inferences: (image1, text1), (image2, text2), (image2, text3) |
| 0 | 2 | 2 inferences: (no image, text1), (no image, text2) |

## Design Rationale

- Repeating the last element (rather than cycling) mirrors ComfyUI's "repeat last input"
  behavior when list inputs are of unequal length.
- Grouped mode intentionally ignores per-item pairing and produces a single output.
