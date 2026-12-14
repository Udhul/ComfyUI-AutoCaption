# Architecture

`__init__.py` registers one V3 `ComfyExtension`. `nodes/` owns schemas, ComfyUI
list semantics, progress, and workflow outputs. `core/providers.py` owns REST
serialization, model metadata, parameter compatibility, and HTTP errors.
`core/http.py` enforces the [network policy](providers.md#network-policy) before
transport. `core/model.py` owns execution-scoped resource ordering, `core/images.py`
encodes provider input and `core/encoders.py` loads sharded native encoders.
`core/json_utils.py` supplies strict JSON parsing.

## Reuse boundaries

Model Connection caches configuration and memory policy. Each Generate supplies
its own prompt, optional images, system prompt, seed and settings. Generation
Settings emits an ordinary JSON STRING so text nodes can supply it too.

Dataset nodes use standard IMAGE/STRING lists. Draw Annotations accepts plain
text directly and produces standard IMAGE/MASK/STRING values. The old parser's
single-consumer custom type survives only to load existing legacy workflows.
Text Condition emits BOOLEAN for existing ComfyUI routing nodes instead of
introducing another branching engine.

Matching Indices turns standard BOOLEAN decisions into an INT list. Reusing those
indices across typed selectors keeps related columns aligned; no separate
dataset-filter object or one-purpose status node is needed.

Text List emits ordinary STRING lists. Extract JSON Value handles strict JSON
Pointer selection; native Format Text assembles reusable multi-input prompts.
Explicit draft/critique/revision stages form an ordinary ComfyUI graph. Native
Generate Text can reuse a compatible CLIP for refinement and conditioning;
there is no second implementation of that node here.

HTTP generation and native diffusion encoding have different contracts. A
provider result is text, never fabricated CONDITIONING. The sharded loader
returns native CLIP and keeps allocation, tokenization, encoding, and offloading
with ComfyUI. Existing ComfyUI-GGUF handles compatible quantized encoders.
See [encoder compatibility](encoders.md) for the exact limits.

## Caching and lifecycle

ComfyUI owns ordinary graph caching. Unchanged generation inputs can reuse
cached text; change a prompt, setting, or seed to request another execution.
Modern and legacy generation nodes declare native non-idempotence so two separate
nodes keep independent results even when their inputs match. This does not disable
the same node's cache reuse across unchanged queues.
A seed is not a promise of determinism on providers that do not support it.
Pure nodes need no extra input hashing, especially no CPU copies of image
batches for fingerprints. Dataset and sharded encoder loading fingerprint source file metadata;
Save Dataset and Unload Model intentionally execute whenever queued.

Generation preserves aligned result/thinking/status lists. List-producing sources
combine their requested items/pages before treating the whole result as empty.
Empty source branches
use ComfyUI's silent ExecutionBlocker so a nonempty downstream model input cannot
accidentally cause execution against an empty text list.

Cached connections never record a permanent `is_loaded` flag. Managed loading
rechecks server residency on each generation execution, so a connection remains
usable after unloading, a server restart, or eviction. LM Studio reuses a live
instance only when its requested load options match. Within this process, a
per-endpoint async lock serializes native LM Studio/Ollama generation and
lifecycle operations. The lock covers a whole batch and is discarded when idle.
It cannot coordinate other applications or different URLs that resolve to the
same external server; use one endpoint spelling throughout a workflow.

ComfyUI manages its own tensors. Model Connection can request local release
and independently unload the selected server instance. See [provider residency
and failures](providers.md#residency-and-failures).

## Scope

The V3 extension API is current; native encoder construction, patcher reloads,
interrupt handling, and execution blockers also depend on ComfyUI internals.
Keep the framework baseline and integration tests together when upgrading.
Frontend modules use ComfyUI's documented relative imports so a deployment URL
prefix is preserved. See the [JavaScript extension contract](https://docs.comfy.org/custom-nodes/js/javascript_overview).

The package supports captioning, prompt preparation/refinement, datasets, and
native encoder reuse. Autonomous tool execution, conversation persistence,
cross-process VRAM balancing, and a general loop engine are outside its contract.
Batch progress is supported; responses return when complete. Extend workflows
with standard ComfyUI nodes before adding a new abstraction here.
