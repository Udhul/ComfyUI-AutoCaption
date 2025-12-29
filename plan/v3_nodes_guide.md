# ComfyUI V3 Node Development Guide for AutoCaption

This guide consolidates ComfyUI’s V3 node migration guidance, node backend behavior, and the implementation details available in the upstream `comfy_api` package. It is intended to be the single source of truth for migrating existing AutoCaption nodes and creating new nodes in the modern V3 schema.

## Sources Consulted

- ComfyUI V3 migration guide: https://docs.comfy.org/custom-nodes/v3_migration
- ComfyUI custom node backend docs (inputs, lists, lazy evaluation, expansion):
  - https://docs.comfy.org/custom-nodes/backend/server_overview
  - https://docs.comfy.org/custom-nodes/backend/more_on_inputs
  - https://docs.comfy.org/custom-nodes/backend/lazy_evaluation
  - https://docs.comfy.org/custom-nodes/backend/lists
  - https://docs.comfy.org/custom-nodes/backend/expansion
- ComfyUI repository V3 API definitions (e.g., `comfy_api/latest/_io.py`, `comfy_api/latest/_ui.py`, `comfy_api/latest/__init__.py`)

---

## 1) Core V3 Concepts (How V3 differs from V1)

### V1 (Legacy)
- Nodes declare `INPUT_TYPES`, `RETURN_TYPES`, `FUNCTION`, `CATEGORY`, etc.
- Methods are instance methods (e.g., `def execute(self, ...)`).
- Registration is via `NODE_CLASS_MAPPINGS`.

### V3 (Modern)
- Nodes inherit from `io.ComfyNode` and define a `Schema` object.
- Inputs/outputs are defined with typed objects, not dictionaries.
- The execution method is always a `@classmethod` named `execute`.
- Nodes are registered via an extension class and `comfy_entrypoint()`.
- `ComfyNode` does not expose instance state. Avoid `__init__`.

**Canonical V3 structure:**
```python
from comfy_api.latest import ComfyExtension, io, ui

class MyNode(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionMyNode",
            display_name="My Node",
            category="autocaption/text & utils",
            inputs=[...],
            outputs=[...],
            description="...",
        )

    @classmethod
    def execute(cls, **kwargs) -> io.NodeOutput:
        # ...
        return io.NodeOutput(result)

class AutoCaptionExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [MyNode]

async def comfy_entrypoint() -> ComfyExtension:
    return AutoCaptionExtension()
```

---

## 2) Schema Definition (V3 replacement for class attributes)

In V3, everything about the node is declared via `io.Schema`.

### Key `Schema` fields
From `comfy_api/latest/_io.py`:
- `node_id`: Unique node id (must be globally unique). **Use AutoCaption prefixes**.
- `display_name`: UI-facing name.
- `category`: Add Node menu category (e.g., `autocaption/text & utils`).
- `description`: Tooltip/hover description.
- `inputs`: List of input objects (`io.String.Input`, `io.Int.Input`, etc.).
- `outputs`: List of output objects (`io.String.Output`, `io.Image.Output`, etc.).
- `hidden`: List of hidden input enums (`io.Hidden.prompt`, etc.).
- `is_input_list`: Equivalent of `INPUT_IS_LIST = True` in V1.
- `is_output_node`: Equivalent of `OUTPUT_NODE = True` in V1.
- `is_deprecated`, `is_experimental`: Deprecation flags.
- `not_idempotent`: Disables cache reuse for non-deterministic nodes.
- `enable_expand`: Allows `NodeOutput(expand=...)` for graph expansion.

**Important:** Input and output IDs must be unique within the same node. If an input is named
`IMAGE`, an output cannot also be `IMAGE`. Use distinct internal IDs and set the desired
UI labels with `display_name` on inputs/outputs.

### Migration mapping (V1 → V3)
| V1 | V3 |
| --- | --- |
| `INPUT_TYPES` | `Schema.inputs` + `Schema.hidden` |
| `RETURN_TYPES` | `Schema.outputs` |
| `RETURN_NAMES` | Use `display_name` per output (supported in Output object) |
| `FUNCTION` | `execute` method (fixed name) |
| `CATEGORY` | `Schema.category` |
| `OUTPUT_NODE` | `Schema.is_output_node` |
| `DEPRECATED` | `Schema.is_deprecated` |
| `EXPERIMENTAL` | `Schema.is_experimental` |
| `INPUT_IS_LIST` | `Schema.is_input_list` |
| `IS_CHANGED` | `fingerprint_inputs` |
| `VALIDATE_INPUTS` | `validate_inputs` |
| `check_lazy_status` | `check_lazy_status` (same name) |

---

## 3) Defining Inputs & Outputs

### Basic inputs (string, int, float, bool)
V3 uses typed input objects, e.g.:
```python
inputs=[
    io.String.Input("text", multiline=True, default="", tooltip="...", force_input=True),
    io.Int.Input("index", default=0, min=-1000, max=1000, display_mode=io.NumberDisplay.number),
    io.Boolean.Input("enabled", default=True),
]
```

### Common ComfyUI types
`io.Image.Input`, `io.Mask.Input`, `io.Latent.Input`, `io.Conditioning.Input`, `io.Model.Input`, `io.VAE.Input`, `io.CLIP.Input`, etc.

### Optional inputs
Every input constructor accepts `optional=True` to model V1’s `optional` section.

### Combo (dropdown)
```python
io.Combo.Input("mode", options=["option_a", "option_b"], default="option_a")
```

### Hidden inputs
V3 uses `Schema.hidden` with `io.Hidden` enums:
```python
hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.extra_pnginfo]
```
These map to the V1 hidden input dict (`PROMPT`, `UNIQUE_ID`, `EXTRA_PNGINFO`, `DYNPROMPT`).

### Custom types
Two approaches:
1) Use `@io.comfytype(io_type="MY_CUSTOM_TYPE")` on a class.
2) Use `io.Custom("MY_CUSTOM_TYPE")` for quick wiring.

### Outputs
Outputs are defined in `Schema.outputs`, e.g.:
```python
outputs=[
    io.String.Output("selected_text"),
]
```

---

## 4) Execute Method & NodeOutput

### Execute signature
- Must be a `@classmethod` named `execute`.
- Returns `io.NodeOutput` (preferred) or a tuple mapped to outputs.

### Returning results + UI data
```python
@classmethod
def execute(cls, text: str) -> io.NodeOutput:
    return io.NodeOutput(text, ui=ui.PreviewText(text))
```

Common UI outputs from `comfy_api/latest/_ui.py`:
- `ui.PreviewImage`
- `ui.PreviewText`
- `ui.PreviewAudio`
- `ui.PreviewVideo`
- `ui.SavedImages`, `ui.SavedAudios` (for disk outputs)

### Execution blocking
Use `ExecutionBlocker` for optional outputs or early failures. V3 also supports `NodeOutput(block_execution=...)` in the lower-level API.

---

## 5) Validation, Lazy Evaluation, and Cache Control

### Input validation (V1 VALIDATE_INPUTS → V3 validate_inputs)
```python
@classmethod
def validate_inputs(cls, **kwargs) -> bool | str:
    if bad_input:
        return "Error message"
    return True
```

### Lazy inputs
Mark inputs as `lazy=True` in the input definition, then implement `check_lazy_status` to decide which lazy inputs should be evaluated.

### Cache control / fingerprinting
Use `fingerprint_inputs` to return a stable hash for caching. Equivalent to V1 `IS_CHANGED`.

### Non-idempotent nodes
Set `Schema.not_idempotent=True` for nodes that must run every time (e.g., random generation without a seed input).

---

## 6) List & Batch Handling

V1 list behavior still applies, but in V3 use `Schema.is_input_list=True` (equivalent to `INPUT_IS_LIST=True`).

- When list input handling is enabled, all inputs are passed as lists.
- The node must handle list inputs and return list outputs.
- This is required to preserve compatibility with batch nodes and list processing.

---

## 7) Node Expansion (GraphBuilder)

For nodes that dynamically build a subgraph, set:
- `Schema.enable_expand=True`
- Return `NodeOutput(expand=graph.finalize())`

Requirements:
- Node IDs must be unique and deterministic across runs.
- Use `GraphBuilder.alloc_prefix()` to avoid collisions.

---

## 8) Extension & Entrypoint (Registration)

V3 replaces `NODE_CLASS_MAPPINGS` with an extension entrypoint.

```python
from comfy_api.latest import ComfyExtension, io

class AutoCaptionExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [TextAdderNode, TextReplacerNode, ...]

async def comfy_entrypoint() -> ComfyExtension:
    return AutoCaptionExtension()
```

**Where to place:**
- In package root `__init__.py` OR a dedicated `entrypoint.py` imported by `__init__.py`.
- The function name must be `comfy_entrypoint` so ComfyUI can discover it.

---

## 9) Applying V3 Patterns to AutoCaption

This section documents how to migrate our existing nodes and how to write new ones consistently.

### 9.1 Naming + IDs
- **Always prefix node IDs** with `AutoCaption` to avoid collisions: e.g., `AutoCaptionTextAdder`.
- Display names should be user-friendly: “Text Adder”, “LMStudio Captioner”, etc.

### 9.2 Node grouping / categories
Keep current categories:
- `autocaption/text & utils`
- `autocaption/debug`
- `autocaption`

### 9.3 Migration targets
Current V1 nodes (all in `nodes/`) should be migrated to V3 classes:
- `nodes/text_utils.py`: `TextAdder`, `TextReplacer`, `ShowText`
- `nodes/utils.py`: `PrintText`, `ListItemSelector`
- `nodes/legacy_lms.py`: `LMStudioCaptioner`

#### Guidance per module
**Text nodes (`text_utils.py`)**
- `TextAdder` / `TextReplacer`:
  - Convert INPUT_TYPES to `Schema.inputs` using `io.String.Input`.
  - `OUTPUT_IS_LIST=True` → handle lists explicitly + use `Schema.is_input_list=True` if needed.
  - Replace `RETURN_TYPES = ("STRING",)` with `outputs=[io.String.Output("text")]`.
- `ShowText`:
  - Use `ui.PreviewText` or our `js/show_text.js` UI depending on the desired UX.
  - Replace `return {"ui": ...}` with `io.NodeOutput(result, ui=...)`.

**Utility nodes (`utils.py`)**
- `PrintText`:
  - Use `Schema.is_output_node=True`.
  - Maintain list-aware behavior with `Schema.is_input_list=True`.
- `ListItemSelector`:
  - If wildcard input is still needed, use `io.Custom("*")` or a dedicated custom type.
  - V3 supports wildcard input validation via `validate_inputs`.

**Legacy LMStudio (`legacy_lms.py`)**
- Decide if legacy should remain V1-only (if it depends on V1 behaviors) or be migrated.
- If migrated:
  - Convert inputs to V3 types and declare `Schema.is_output_node=True` if it drives workflow end.
  - For network calls, consider `Schema.not_idempotent=True` to prevent cache reuse when appropriate.

### 9.4 Shared patterns we should standardize
- **No `__init__`**: all node logic should be in class methods.
- **Always return `io.NodeOutput`** for clarity and UI attachments.
- **Use `validate_inputs`** for error messages, not try/except that hides validation errors.
- **Use `fingerprint_inputs`** for nodes where cache identity must be stable and explicit (e.g., text manipulation).
- **Prefer `comfy_api.latest`** for new nodes unless pinned versions are needed.

---

## 10) Suggested V3 Skeleton for AutoCaption Nodes

```python
from comfy_api.latest import io, ui

class AutoCaptionTextAdder(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AutoCaptionTextAdder",
            display_name="Text Adder",
            category="autocaption/text & utils",
            description="Adds prefix and postfix text.",
            inputs=[
                io.String.Input("text", force_input=True),
                io.String.Input("prefix", multiline=True, default=""),
                io.String.Input("postfix", multiline=True, default=""),
            ],
            outputs=[
                io.String.Output("text")
            ],
            is_input_list=True,
        )

    @classmethod
    def execute(cls, text, prefix, postfix) -> io.NodeOutput:
        # text arrives as list when is_input_list=True
        values = text if isinstance(text, list) else [text]
        result = [f"{prefix}{item}{postfix}" for item in values]
        return io.NodeOutput(result)
```

---

## 11) Checklist for New Nodes

1. **Decide node category** (`autocaption/*`).
2. **Define unique `node_id`** with `AutoCaption` prefix.
3. **Write `define_schema`** with inputs/outputs/description.
4. **Implement `execute`** as a classmethod.
5. **Add validation/lazy behavior** if needed.
6. **Attach UI output** using `ui.*` helpers if the node has a visual output.
7. **Add to extension registry** (`AutoCaptionExtension.get_node_list`).
8. **Avoid `NODE_CLASS_MAPPINGS` for V3 nodes**.

---

## 12) Recommended Migration Roadmap for This Repo

1. **Create V3 entrypoint** in the package root (`__init__.py` or new `entrypoint.py`).
2. **Migrate one module at a time**:
   - `text_utils.py`
   - `utils.py`
   - `legacy_lms.py`
3. **Keep legacy V1 nodes isolated** if needed (separate module or compatibility flag).
4. **Update JS integration** to use `ui.PreviewText` or keep custom UI channel in NodeOutput.
5. **Add regression tests** for text utilities and legacy nodes.

---

## 13) Notes on Compatibility

- V3 nodes are forward-looking and align with ComfyUI’s API evolution.
- If we need to keep older ComfyUI compatibility, we can:
  - ship both V1 and V3 nodes (separate modules), or
  - keep V1 nodes in `nodes/legacy_*` and only migrate new nodes to V3.

This guide should be updated whenever ComfyUI releases a new API version (e.g., `comfy_api.v0_0_3`).
