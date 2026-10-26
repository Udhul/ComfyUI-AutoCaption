# Architecture

`__init__.py` registers one V3 `ComfyExtension`. `nodes/` owns schemas, ComfyUI
list semantics, progress, and workflow outputs. `core/providers.py` owns REST
serialization, model metadata, parameter compatibility, and HTTP errors.
`core/model.py` owns execution-scoped resource ordering; `core/images.py` owns
provider image encoding. Discovery has a small server route and an explicit
frontend refresh action because endpoints differ per node.

## Reuse boundaries

A Model Connection returns configuration, not a loaded Python model or socket.
It can feed any number of Generate nodes, each with its own prompt, optional
images, system prompt, template, and parameters. Generation Settings emits
ordinary JSON STRING, so text nodes and externally authored settings work too.
There are no separate provider/credentials/prompt/request nodes required for the
basic workflow, and no unused model registry or reference-counting layer.

Dataset nodes use standard IMAGE/STRING lists. Draw Annotations accepts plain
text directly and produces standard IMAGE/MASK/STRING values. The old parser's
single-consumer custom type survives only to load existing legacy workflows.
Text Condition emits BOOLEAN for existing ComfyUI routing nodes instead of
introducing another branching engine.

## Caching and lifecycle

ComfyUI owns ordinary graph caching. Unchanged generation inputs can reuse
cached text; change a prompt, setting, or seed to request another execution.
A seed is not a promise of determinism on providers that do not support it.
Pure nodes need no extra input hashing, especially no CPU copies of image
batches for fingerprints. Dataset loading fingerprints source file metadata;
Save Dataset and Unload Model intentionally execute whenever queued.

Cached connections never record a permanent `is_loaded` flag. Managed loading
rechecks server residency on each generation execution, so a connection remains
usable after unloading, a server restart, or eviction. LM Studio reuses a live
instance only when its requested load options match. Within this process, a
per-endpoint async lock serializes native LM Studio/Ollama generation and
lifecycle operations. The lock covers a whole batch and is discarded when idle.
It cannot coordinate other applications or different URLs that resolve to the
same external server; use one endpoint spelling throughout a workflow.

Memory policy is explicit. Server allocations cannot be accurately accounted
for by ComfyUI's in-process tensor model manager. The package does not pretend
that an HTTP model is a ComfyUI `ModelPatcher`, guess model sizes, or claim
automatic VRAM swapping across processes. Optional local release calls the
real ComfyUI memory helpers; optional server unload targets the selected
instance. See [provider residency and failures](providers.md#residency-and-failures).

## Backlog disposition

The working paths now replace the previous inference/proxy placeholders:
provider/model selection, multi-provider text/vision generation, shared settings,
progress and cancellation, dataset input/output, text predicates, manual unload,
annotation rendering, and real framework integration tests.

The former planning directory also proposed reference-counted remote models,
automatic cross-process VRAM balancing, separate vision-only loader classes,
and mandatory unloading. These are replaced by the simpler policies above:
metadata filtering in one loader, execution-scoped operations, and opt-in memory
controls. Speculative agent/tool execution, conversation persistence, token
streaming, and general automation engines are outside this captioning package's
implemented contract. Batch progress is supported; responses return when complete.
