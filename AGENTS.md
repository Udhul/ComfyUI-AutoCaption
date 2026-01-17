# Developer & Agent Guidelines (ComfyUI Custom Nodes)

**SYSTEM CRITICAL:** The instructions in **Section 1 (Strict Modification Protocol)** are absolute. Failure to adhere to them results in immediate rejection of the code.

This document outlines the coding standards, modification protocols, and design philosophies for developing ComfyUI Custom Nodes (specifically targeting the **V3 Schema**). Adherence to these guidelines is mandatory to ensure compatibility with ComfyUI Manager, proper integration with the ComfyUI execution context, and long-term maintainability.
Specific project and development documentation and specifications are stored in plan/.

### 1. Strict Modification Protocol (Git Diffs & Output)
**Objective:** Maintain a pristine `git diff`. The reviewer must be able to see *only* the logic changes requested.
**Output Requirement:** You must generally output the **FULL** file content to ensure context is correct, but the lines within it must remain frozen unless specific logic requires a change.

*   **The Golden Rule:** If a line of code is not directly required to change to satisfy the prompt, **it must remain identical character-for-character**.
    *   **NO Auto-Formatting:** Do not run formatters (like Black, Autopep8, or Ruff) on the whole file. Only format the specific lines you wrote.
    *   **NO Whitespace Noise:** Do not remove existing blank lines. Do not remove trailing whitespace on untouched lines. Do not add newlines between existing functions unless you are inserting code there.
    *   **NO Import Reordering:** Do not reorder imports or move functions for "style" points. Only add new imports if missing.
    *   **NO Context Destruction:** Do not remove existing comments or docstrings in parts of the code not directly affected by the change.
*   **Surgical Edits Only:**
    *   Do not "cleanup" code that is outside the scope of the request.
    *   Do not rewrite existing node logic unless specifically asked.
*   **Verification:** Before outputting, ask: *"If I run `git diff` on this, will I see changes that are unrelated to the specific request?"* If yes, revert them.
*   Specify which file the response updates (e.g., `nodes/image_processing.py`) followed by the full file content.

### 2. Core Philosophy
*   **ComfyUI Native First:** Do not reinvent the wheel. Use existing ComfyUI utilities whenever possible.
    *   Use `folder_paths` for file resolution.
    *   Use `comfy.model_management` for device handling (GPU/CPU).
    *   Use `comfy.utils` for progress bars and common helpers.
*   **No Silos (Interoperability):** Nodes must output standard ComfyUI types (`IMAGE`, `LATENT`, `MASK`, `MODEL`, `CLIP`) unless absolutely impossible.
    *   *Forbidden:* Creating custom types just to pass data between two of your own nodes (e.g., `MY_CUSTOM_IMAGE_WRAPPER`) if a standard type would suffice.
*   **Minimal Overhead:** Write the least amount of code necessary to achieve the functionality. Avoid over-engineering.
*   **Reduce Complexity:** Prefer simple, linear logic over complex abstractions unless absolutely necessary for scalability.
*   **DRY (Don't Repeat Yourself):** Extract shared logic (like tensor conversions or image resizing) into a `utils.py` file to be imported by multiple nodes.
*   **Readability:** Code is read more often than it is written. Optimize for human readability.
    *   *Constraint:* This applies to **new** code. Do not rewrite existing working code just to make it "more readable" unless explicitly asked.

### 3. Documentation & Node Metadata (V3 Schema)
*   **Timeless Comments:** Comments must describe **what** the code does or **why** it does it (architecturally).
    *   **Forbidden:** "Changed by Agent," "Fixing bug requested by user," or "WIP."
    *   **Forbidden:** "Changed to..." or "Updated..." style comments. We do not want inline changelogs. If a comment is required, it must describe the *function*, not the *change*.
    *   **Forbidden:** Commented-out dead code. Delete it if it is unused.
*   **Docstrings:** All node classes, methods and functions must have a Python docstring describing arguments, return values, and side effects: Inputs and expected outputs.
*   **Block-Level Comments:** Use comments sparingly within function bodies. Only comment on complex logic blocks that are not self-explanatory.
    *   *Bad:* `# increment i` -> `i += 1`
    *   *Good:* `# Scale the signal range to match the widget's internal slider values`
*   **ComfyUI V3 Metadata:**
    *   Metadata is defined in the `define_schema` method, not as class attributes.
    *   **NODE_ID:** Must be globally unique and include a project prefix (e.g., `MyProject_Brightness`).
    *   **CATEGORY:** Must be consistent across the project (e.g., `my_project/adjustments`).
    *   **DISPLAY_NAME:** Human readable name for the UI.

**Example (V3 Implementation):**

```python
import torch
from comfy_api.latest import io, ui

class ExampleBrightnessNode(io.ComfyNode):
    """
    Adjusts the brightness of an input image batch.
    Follows ComfyUI standard BCHW/BHWC conventions using V3 API.
    """
    
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MyProject_Brightness",
            display_name="Adjust Brightness",
            category="my_project/adjustments",
            description="Multiplies image pixel values by a factor.",
            inputs=[
                io.Image.Input("image"),
                io.Float.Input("factor", default=1.0, min=0.0, max=2.0, step=0.01),
            ],
            outputs=[
                io.Image.Output("brightened_image")
            ]
        )

    @classmethod
    def execute(cls, image, factor) -> io.NodeOutput:
        # ComfyUI images are float32 [0, 1] tensors in shape [B, H, W, C]
        try:
            result = torch.clamp(image * factor, 0.0, 1.0)
            return io.NodeOutput(result)
        except Exception as e:
            # Raise ValueError so ComfyUI highlights the node in red
            raise ValueError(f"Error adjusting brightness: {e}")
```

### 4. Code Structure & Style (V3 Schema)
*   **Inheritance & Schema:**
    *   Nodes must inherit from `io.ComfyNode` (imported from `comfy_api.latest`).
    *   Do **NOT** use `INPUT_TYPES` or `RETURN_TYPES` dictionaries. Use `define_schema` returning `io.Schema`.
    *   Inputs and Outputs must be defined using strict V3 types (`io.String.Input`, `io.Image.Output`, etc.).
*   **Tensor Handling:**
    *   Respect the ComfyUI standard: Images are generally `[B, H, W, C]` float32 tensors. Latents are `[B, C, H, W]`.
    *   If using `PIL` or `OpenCV`, convert back to `torch.Tensor` immediately before returning.
*   **Imports:**
    *   Lazy import heavy dependencies inside the node execution method or use `try/except` imports at the top level to prevent the whole node pack from crashing if a library is missing.

### 5. Project Structure & Packaging (Manager Compatible)
*   **Package Management:**
    *   Use `uv` for dependency management.
    *   Maintain a `pyproject.toml` for dependencies and build configuration.
    *   Include a `requirements.txt` for legacy fallback.
*   **Entry Point (`__init__.py`):**
    *   **Do NOT** use `NODE_CLASS_MAPPINGS` for V3 nodes.
    *   Use the `ComfyExtension` pattern.
    *   The root `__init__.py` must export a `comfy_entrypoint` async function.
    *   Include `__all__ = ['comfy_entrypoint']`.

### 6. Execution & Error Handling
*   **No Crashes:** Never crash the ComfyUI server. Capture exceptions inside the `execute` method and raise a `ValueError` or `RuntimeError` with a descriptive message. This ensures the error is displayed on the Node in the UI.
*   **Progress Reporting:** If a node takes a long time (e.g., inference), use `comfy.model_management.throw_exception_if_processing_interrupted()` to allow the user to cancel execution via the UI.
*   **Resource Management:**
    *   Do not hardcode file paths. Use `os.path.join(folder_paths.get_input_directory(), filename)`.
    *   Clean up VRAM if you are doing heavy custom processing by explicitly deleting tensors if they are no longer needed before the return.