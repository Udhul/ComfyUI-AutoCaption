# ComfyUI V3 Node Development Guide (Generalized)

This guide consolidates ComfyUI’s V3 node migration guidance, node backend behavior, and the implementation details available in the upstream `comfy_api` package. It is intended to be a reusable reference for migrating existing nodes and creating new nodes in the modern V3 schema across any project.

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
            node_id="MyProjectMyNode",
            display_name="My Node",
            category="my_project/text & utils",
            inputs=[...],
            outputs=[...],
            description="...",
        )

    @classmethod
    def execute(cls, **kwargs) -> io.NodeOutput:
        # ...
        return io.NodeOutput(result)

class MyProjectExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [MyNode]

async def comfy_entrypoint() -> ComfyExtension:
    return MyProjectExtension()
```

---

## 2) Schema Definition (V3 replacement for class attributes)

In V3, everything about the node is declared via `io.Schema`.

### Key `Schema` fields
From `comfy_api/latest/_io.py`:
- `node_id`: Unique node id (must be globally unique). Use a project-specific prefix.
- `display_name`: UI-facing name.
- `category`: Add Node menu category (e.g., `my_project/text & utils`).
- `description`: Tooltip/hover description.
- `inputs`: List of input objects (`io.String.Input`, `io.Int.Input`, etc.).
- `outputs`: List of output objects (`io.String.Output`, `io.Image.Output`, etc.).
- `hidden`: List of hidden input enums (`io.Hidden.prompt`, etc.).
- `is_input_list`: Equivalent of `INPUT_IS_LIST = True` in V1.
- `is_output_node`: Equivalent of `OUTPUT_NODE = True` in V1.
- `is_deprecated`, `is_experimental`: Deprecation flags.
- `is_api_node`: Marks a node as an API node (adds auth/api key hidden inputs).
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

## 3) Inputs & Outputs (Types, Widgets, and Options)

### Base input/output fields (applies to all inputs/outputs)
Inputs (`io.*.Input`) share these common options:
- `id`: Internal name (unique within node).
- `display_name`: UI label (optional).
- `optional`: Allow missing input.
- `tooltip`: Hover text.
- `lazy`: Defer evaluation until `check_lazy_status` requests it.
- `raw_link`: When true, provides raw link data instead of evaluated value.
- `extra_dict`: Escape hatch for frontend metadata.

Widget-based inputs (e.g., `io.String.Input`, `io.Int.Input`) also support:
- `default`: Default widget value.
- `socketless`: Render widget without input socket.
- `force_input`: Require a link even if a widget exists.

Outputs (`io.*.Output`) support:
- `display_name`: UI label.
- `tooltip`: Hover text.
- `is_output_list`: Marks the output as list output (`OUTPUT_IS_LIST`).

### Common widget parameters by type
**Boolean** (`io.Boolean.Input`)
- `default`, `label_on`, `label_off`

**Int** (`io.Int.Input`)
- `default`, `min`, `max`, `step`, `display_mode`, `control_after_generate`

**Float** (`io.Float.Input`)
- `default`, `min`, `max`, `step`, `round`, `display_mode`

**String** (`io.String.Input`)
- `default`, `multiline`, `placeholder`, `dynamic_prompts`

**Combo** (`io.Combo.Input`)
- `options`, `default`, `control_after_generate`, `upload`, `image_folder`, `remote`

**MultiCombo** (`io.MultiCombo.Input`)
- `options`, `default`, `placeholder`, `chip`

### Other common ComfyUI types
`io.Image`, `io.Mask`, `io.Latent`, `io.Conditioning`, `io.Model`, `io.VAE`, `io.CLIP`, `io.Audio`, `io.Video`,
`io.ControlNet`, `io.LoraModel`, `io.ClipVision`, `io.Sampler`, `io.Sigmas`, and more are available in
`comfy_api/latest/_io.py`. Use these where appropriate to match built-in node types.

### Optional inputs
Every input constructor accepts `optional=True` to model V1’s `optional` section.

### Custom and dynamic types
Two approaches:
1) Use `@io.comfytype(io_type="MY_CUSTOM_TYPE")` on a class.
2) Use `io.Custom("MY_CUSTOM_TYPE")` for quick wiring.

For wildcard or dynamic matching, consider:
- `io.AnyType` / `io.MultiType` (wildcards)
- `io.MatchType` for dynamic matching
- `io.DynamicCombo` / `io.Autogrow` for dynamically-generated input sets

---

## 4) Hidden Inputs

V3 uses `Schema.hidden` with `io.Hidden` enums:
```python
hidden=[io.Hidden.prompt, io.Hidden.unique_id, io.Hidden.extra_pnginfo]
```

Available hidden enums:
- `io.Hidden.unique_id` (node id on the client)
- `io.Hidden.prompt` (full prompt)
- `io.Hidden.extra_pnginfo` (PNG metadata dict)
- `io.Hidden.dynprompt` (dynamic prompt for expansion)
- `io.Hidden.auth_token_comfy_org`, `io.Hidden.api_key_comfy_org`

`Schema.finalize()` automatically adds the auth/api key hidden values when `is_api_node=True`, and
adds prompt/extra_pnginfo when `is_output_node=True`.

---

## 5) Execute Method & NodeOutput

### Execute signature
- Must be a `@classmethod` named `execute`.
- Returns `io.NodeOutput` (preferred) or a tuple mapped to outputs.

### Returning results + UI data
```python
@classmethod
def execute(cls, text: str) -> io.NodeOutput:
    return io.NodeOutput(text, ui=ui.PreviewText(text))
```

`io.NodeOutput` accepts:
- `*args` for output values
- `ui=...` for UI payloads

---

## 6) Loader + Inference Node Split (Project-Specific Guidance)

For this project, the LLM/VL workflow is intentionally split into a **loader node** and an **inference node** to match ComfyUI execution semantics and resource control:

### Loader Node
- Responsible for resolving configuration and creating/loading the model.
- Outputs a `ModelProxy` object, which encapsulates backend selection, model identity, and configuration.
- Executes once per input change, caching the `ModelProxy` for reuse by downstream nodes.

### Inference Node
- Consumes the `ModelProxy` output from the loader.
- Executes per workflow run or per batch item as ComfyUI schedules it.
- Hosts the **offload toggles** and explicit unload behavior (e.g., `unload_after_execution`).

### Node I/O Contract
- **Loader output**: `ModelProxy`
- **Inference input**: `ModelProxy`

This split ensures that model initialization is isolated to the loader while runtime behaviors (sessions, prompt execution, and VRAM offloading) remain on the inference node.

### Backward Compatibility Note
The legacy LMS node in `nodes/legacy_lms.py` remains unchanged and continues to operate as-is.
- `expand=...` for node expansion (GraphBuilder)
- `block_execution=...` to block downstream execution

`NodeOutput` also supports `ExecutionBlocker` (from `comfy_execution.graph_utils`) for conditional blocking.

### Common UI outputs (`comfy_api/latest/_ui.py`)
- `ui.PreviewImage`, `ui.PreviewMask`
- `ui.PreviewText`
- `ui.PreviewAudio`
- `ui.PreviewVideo`
- `ui.PreviewUI3D`
- `ui.SavedImages`, `ui.SavedAudios`

---

## 6) Validation, Lazy Evaluation, and Cache Control

### Input validation (V1 VALIDATE_INPUTS → V3 validate_inputs)
```python
@classmethod
def validate_inputs(cls, **kwargs) -> bool | str:
    if bad_input:
        return "Error message"
    return True
```

### Lazy inputs
Mark inputs as `lazy=True` in the input definition, then implement `check_lazy_status` to decide which
lazy inputs should be evaluated.

### Cache control / fingerprinting
Use `fingerprint_inputs` to return a stable hash for caching. Equivalent to V1 `IS_CHANGED`.

### Non-idempotent nodes
Set `Schema.not_idempotent=True` for nodes that must run every time (e.g., random generation without a seed input).

---

## 7) List & Batch Handling

V1 list behavior still applies, but in V3 use `Schema.is_input_list=True` (equivalent to `INPUT_IS_LIST=True`).

- When list input handling is enabled, all inputs are passed as lists.
- The node must handle list inputs and return list outputs.
- This is required to preserve compatibility with batch nodes and list processing.

---

## 8) Node Expansion (GraphBuilder)

For nodes that dynamically build a subgraph, set:
- `Schema.enable_expand=True`
- Return `NodeOutput(expand=graph.finalize())`

Requirements:
- Node IDs must be unique and deterministic across runs.
- Use `GraphBuilder.alloc_prefix()` to avoid collisions.

---

## 9) Extension & Entrypoint (Registration)

V3 replaces `NODE_CLASS_MAPPINGS` with an extension entrypoint.

```python
from comfy_api.latest import ComfyExtension, io

class MyProjectExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [TextAdderNode, TextReplacerNode, ...]

async def comfy_entrypoint() -> ComfyExtension:
    return MyProjectExtension()
```

**Where to place:**
- In package root `__init__.py` OR a dedicated `entrypoint.py` imported by `__init__.py`.
- The function name must be `comfy_entrypoint` so ComfyUI can discover it.

---

## 10) Project-Specific Conventions (Template)

Use this section to document conventions for your project. Suggested topics:

### 10.1 Naming + IDs
- Prefix node IDs with a stable project identifier to avoid collisions (e.g., `MyProjectTextAdder`).
- Keep display names user-friendly and consistent.

### 10.2 Node grouping / categories
- Decide on a category structure (e.g., `my_project/text & utils`, `my_project/debug`).

### 10.3 Migration targets
- List the modules that need migration, with notes on any special handling.
- Example structure:
  - `nodes/text_utils.py`: text manipulation nodes
  - `nodes/utils.py`: debugging utilities
  - `nodes/legacy_backend.py`: legacy compatibility

### 10.4 Shared patterns to standardize
- Avoid `__init__` state in nodes.
- Prefer `io.NodeOutput` for clarity and UI attachments.
- Use `validate_inputs` to surface friendly errors.
- Use `fingerprint_inputs` when cache identity must be explicit.

---

## 11) Suggested V3 Skeleton (Reusable)

```python
from comfy_api.latest import io, ui

class MyProjectTextAdder(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MyProjectTextAdder",
            display_name="Text Adder",
            category="my_project/text & utils",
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

## 12) Checklist for New Nodes

1. **Decide node category** (e.g., `my_project/*`).
2. **Define unique `node_id`** with a project-specific prefix.
3. **Write `define_schema`** with inputs/outputs/description.
4. **Implement `execute`** as a classmethod.
5. **Add validation/lazy behavior** if needed.
6. **Attach UI output** using `ui.*` helpers if the node has a visual output.
7. **Add to extension registry** (`MyProjectExtension.get_node_list`).
8. **Avoid `NODE_CLASS_MAPPINGS` for V3 nodes**.

---

## 13) Recommended Migration Roadmap (Generic)

1. **Create V3 entrypoint** in the package root (`__init__.py` or `entrypoint.py`).
2. **Migrate one module at a time** (identify a sensible order for your project).
3. **Keep legacy V1 nodes isolated** if needed (separate module or compatibility flag).
4. **Update JS integration** to use `ui.PreviewText` or custom UI channels in NodeOutput.
5. **Add regression tests** for migrated nodes.

---

## 14) Notes on Compatibility

- V3 nodes are forward-looking and align with ComfyUI’s API evolution.
- If you need older ComfyUI compatibility, you can:
  - ship both V1 and V3 nodes (separate modules), or
  - keep V1 nodes in `nodes/legacy_*` and only migrate new nodes to V3.

This guide should be updated whenever ComfyUI releases a new API version (e.g., `comfy_api.v0_0_3`).
