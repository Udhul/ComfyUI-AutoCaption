# LMStudioCaptioner (Legacy) Validation Issue

## Problem statement
The legacy `LMStudioCaptioner` node currently fails validation when a `STRING` input is connected to the `message` slot from another node (e.g., multiline text nodes, text adder, index selector). The UI reports:

```
Prompt outputs failed validation:
AutoCaptionLMSCaptioner:
- Custom validation failed for node: model_name - Provide at least one non-empty message.
```

This error only occurs when the `message` input is linked from another node. The internal multiline widget works, but external `STRING` links cause the validation to fail before the linked node executes.

## Wanted behavior
- The node must accept external `STRING` inputs for `message` (single or list) without failing validation.
- The internal multiline widget should continue to work as a default prompt when no link is connected.
- `message` is required and must contain at least one non-empty string at execution time.
- `IMAGE` is optional and can be empty, single, or multiple.
- In `per_input` mode, the node should map text and image inputs per entry (repeat the shorter list when lengths differ).
- In `grouped` mode, the node should send all text inputs in one request and all images in one request (combine text entries into one prompt if multiple are provided).
