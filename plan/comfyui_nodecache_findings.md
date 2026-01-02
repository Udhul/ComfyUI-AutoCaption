# Cache findings for LMStudio captioner → text utilities → CLIPTextEncode

## Summary
This document captures findings from a focused review of ComfyUI caching and execution logic as it relates to the LMStudio captioner, text utility nodes (ShowText, selectors, batch creators), and downstream CLIP text encoding. The goal is to avoid repeating analysis and to provide a reference for future fixes.

## Key observations

### 1) Cache eviction can trigger recomputation even when inputs are unchanged
ComfyUI’s caching is not strictly persistent. Depending on cache mode and memory pressure, cached outputs can be evicted and recomputed later with the same inputs. This can look “random,” especially after waiting or when the system is under memory pressure.

**Where:**
- `ComfyUI/comfy_execution/caching.py`
  - `LRUCache.clean_unused()` evicts entries when cache size is exceeded.
  - `RAMPressureCache.poll()` evicts entries when available RAM is low.

**Implication:**
A node can be re-executed even if its inputs are unchanged, because the cache entry has been removed.

### 2) Cached nodes still emit “executed” events
When a cached output is used, ComfyUI still sends an “executed” event to the UI client. This can make it look like a node re-ran, even though it was served from cache.

**Where:**
- `ComfyUI/execution.py` → `execute()`
  - Cached branch: `server.send_sync("executed", ...)` is called before returning cached output.

**Implication:**
The UI can show activity even when the node is using cached output. Downstream nodes still receive outputs and may rerun if their cache is invalid/missing.

### 3) Output-node designation does not control upstream caching
`is_output_node=True` only affects output-node selection and validation. It does not participate in cache invalidation or fingerprinting.

**Where:**
- `ComfyUI/execution.py` and `ComfyUI/comfy_execution/graph.py` for output node collection.
- `nodes/text_utils.py` for `ShowText` schema.

**Implication:**
Removing `is_output_node=True` from `ShowText` does not explain reruns when `ShowText` is not in the graph.

### 4) CLIPTextEncode lacks explicit change detection
`CLIPTextEncode` does not define its own `IS_CHANGED`/`fingerprint_inputs` for stable fingerprints. It relies on upstream caching and graph signatures to avoid re-execution.

**Where:**
- `ComfyUI/nodes.py` → `class CLIPTextEncode`

**Implication:**
If upstream cache entries are evicted, `CLIPTextEncode` will recompute, even if text input is unchanged.

## Notes on current LMStudio/text utilities
- Stable fingerprinting for LMStudio captioner and text utilities was added, which should help when cache entries remain available.
- This does not prevent recomputation if cache entries are evicted (LRU / RAM pressure) or if intermediate caches are cleared.

## References
- `ComfyUI/comfy_execution/caching.py`
- `ComfyUI/execution.py`
- `ComfyUI/nodes.py`
- `nodes/text_utils.py`
