# Technical Specification: ModelProxy Class Implementation

## 1. Overview

The `ModelProxy` class will encapsulate model state and configuration to support future backend adapter patterns while maintaining backward compatibility with existing LMStudioCaptioner functionality. This implementation aligns with ComfyUI's execution model where nodes execute once but can be reused across workflows.

## 2. Requirements (Based on Revised Plan)

### Core Functionalities:
- **State Management**: Track current model instance, configuration, loading/unloading status
- **Configuration Storage**: Store model parameters like temperature, seed, keepModelInMemory flags
- **Resource Management**: Handle VRAM/VRAM unloading with explicit control from inference nodes
- **Backend Abstraction**: Prepare architecture for multiple backend support (LM Studio, OpenAI API protocol standard)
- **ComfyUI Integration**: Work seamlessly with ComfyUI's node execution model
- **Capability Signaling**: Clearly expose backend features for UI and node behavior

### Design Principles:
- **Modularity**: Minimal coupling between components
- **Extensibility**: Easy to add new backends later  
- **Backward Compatibility**: Existing nodes should continue working unchanged
- **Simplicity**: No unnecessary complexity added for reference counting or automatic cleanup
- **ComfyUI Node Lifecycle Awareness**: Understand that model loading happens at loader node execution time, while unloading occurs when inference nodes execute

### Critical Clarifications from ComfyUI Behavior:
1. **Load/Unload Separation**:
   - Loader nodes load once per input change → `load_model()` 
   - Inference nodes execute multiple times in workflow → `unload_after_execution` control
2. **Memory Management Control**:
   - `keepModelInMemory` (loader parameter) = whether model stays cached in RAM after VRAM unload  
   - `unload_after_execution` (inference parameter) = explicit VRAM unload decision from inference node
3. **Resource Sharing**: Multiple inference nodes may reference same ModelProxy for shared usage

## 3. Technical Specification  

### 3.1 Class Interface: ModelProxy

The `ModelProxy` class will serve as a central abstraction layer that manages model state and configuration. It will encapsulate the following responsibilities:

- Model identification through name and unique identifier based on configuration
- Backend type specification (LM Studio server via lmstudio python SDK (current, legacy), OpenAI API protocol, etc.)
- Configuration parameter storage including backend-specific settings
- Loading and unloading state tracking for memory management
- Resource lifecycle control with distinction between RAM retention and VRAM cleanup
- Explicit local/remote backend handling for connection lifecycle and caching behavior

### 3.1.1 Capability Matrix (Per Backend)
Backends should advertise a minimal set of capabilities so loader/inference nodes can adapt behavior or UI defaults:

| Capability | Description | Notes |
| --- | --- | --- |
| `supports_offload` | Backend can unload/reload model resources on demand | Typically true for local backends with VRAM management hooks |
| `supports_keep_in_memory` | Backend can keep a model resident in RAM after VRAM offload | Local backends that separate RAM/VRAM can enable this |
| `supports_sessions` | Backend supports per-session conversational state | Enables session ID inputs/outputs in inference node |

The `ModelProxy` should expose these capabilities in a simple dictionary (or structured fields) so the UI can disable incompatible toggles and the inference node can skip unsupported behaviors.

### 3.1.2 Local vs Remote Backend Handling
Backends should be explicitly categorized to avoid ambiguous behavior:
- **Local backends** (LM Studio SDK, local runtime):
  - Use `load_model()` to allocate RAM/VRAM.
  - Honor `keepModelInMemory` for RAM retention.
  - Allow VRAM offload via inference node `unload_after_execution`.
- **Remote backends** (OpenAI-compatible HTTP APIs or hosted services):
  - `load_model()` is a lightweight connection or metadata fetch.
  - No VRAM/CPU memory control is available; offload flags should be ignored or disabled.
  - `keepModelInMemory` is treated as a no-op, but retained in config for parity.

These categories map cleanly onto **SDK-based** vs **API-based** backends:
- **SDK-based (local/system-context)**: richer controls and direct resource management.
- **API-based (standardized HTTP)**: limited to the API contract, even when pointing at local servers.
  - Prefer supporting common standards in a single API loader (e.g., OpenAI-compatible REST, Ollama).

### 3.2 Class Interface: ModelBackendInterface

The abstract `ModelBackendInterface` will define the contract that all backend implementations must follow, ensuring consistency across different LLM/VL services while maintaining ComfyUI compatibility.

### 3.3 Class Interface: LMStudioBackend

The concrete `LMStudioBackend` class will implement the specific logic required for LM Studio integration, adapting existing functionality to work with the new proxy architecture.

### 3.4 Class Interface: ModelRegistry

The `ModelRegistry` singleton class will provide centralized management of active model instances, enabling:
- Unique identification of model instances based on name and configuration
- Resource cleanup when no longer referenced by any nodes
- Efficient retrieval of existing model proxies to avoid duplicate loading

## 4. Implementation Plan

### Sprint 1: Core ModelProxy Class and Registry

#### Tasks:
- Define `ModelProxy` class with all required attributes, properties, and methods for state management
- Add configuration handling capabilities including keepModelInMemory flag
- Design unique identifier generation mechanism using model name and config hash
- Create `ModelRegistry` singleton for global model instance management

### Sprint 2: Backend Abstraction Layer

#### Tasks:
- Define abstract `ModelBackendInterface` with required methods for backend operations
- Implement concrete `LMStudioBackend` class for LM Studio integration
- Design error handling framework for backend operation failures

### Sprint 3: Integration and Refactoring

#### Tasks:
- Modify existing LMStudioCaptioner node to utilize proxy pattern instead of direct VRAM management
- Update loader nodes to create and return ModelProxy objects  
- Implement shared resource handling between loader/inference nodes
- Add proper error recovery mechanisms for model operations

### Sprint 4: Testing and Validation

#### Tasks:
- Develop test cases for basic functionality
- Validate VRAM loading/unloading works correctly in ComfyUI context
- Ensure backward compatibility with existing workflows
- Create comprehensive testing suite for edge cases

## 5. Integration Context with ComfyUI Workflow Execution

### Loader Node Behavior (Single Execution):
1. **On Execution**: Creates/loads ModelProxy via `load_model()`  
2. **Configuration Transfer**: Passes configuration parameters to inference node
3. **Resource Management**: Handles VRAM offloading only at model loading time (when model is needed by the inference node)

### Inference Node Behavior (Multiple Executions):
1. **On First Execution**:
   - Receives ModelProxy object with config  
   - Uses the loaded model instance for inference 
2. **Per Execution**: Processes single- or batch of images/texts using configured backend
3. **After Execution**: Decides whether to unload based on `unload_after_execution` flag:
   - If True: calls `unload_model()` immediately regardless of other nodes in workflow
   - If False: keeps model loaded for subsequent inference nodes in workflow

Functionally, the inference node can be compared to the ComfyUI "KSampler" node, etc. Which takes a model input, from Load Checkpoint node (which can be compared to our model loader node). Actual model loading/ reload after swap happens on demand, when the infernece node is triggered, using ComfyUI's built in resource management functions, with offloading/swap events. We should build in a similar way, relying on existing ComfyUI framework integration and handlers.

**Important Clarification on Unload Logic:**
The model will ONLY be unloaded when explicitly requested by the `unload_after_execution` boolean flag in the inference node, or when ComfyUI requests more resources than available for current node execution (may happen when requesting to laod diffusion model, etc and not enough system resources because the LLM/VLLM model is occupying the VRAM. So we should integrate with - and allow ComfyUI's resource management system to unload/swap our model loaded in the backend. If our model is unloaded when an inference node triggers, it will simply be reloaded, unloading ComfyUI models if needed to fit our model). 

The actual ComfyUI VRAM unloading decisions are controlled entirely by:
- `unload_after_execution` flags on individual inference nodes (True/False)
- ComfyUI's built-in memory swapping behavior based on available resources  
- Manual unload control via dedicated node when needed

## 6. Key Implementation Notes

### Configuration Transfer:
- Loader nodes forward config parameters (seed, keepModelInMemory) to inference nodes 
- These become part of the ModelProxy configuration that gets used for inference
- The "keep in memory" flag is preserved as a proxy attribute rather than being controlled by individual nodes 

### Unload Control:
- Inference node controls `unload_after_execution` behavior (True/False)
- This determines if model should be immediately unloaded after this execution  
- If False, model stays available for subsequent inference steps in the workflow

Importantly, the approach aligns with ComfyUI's workflow semantics where nodes execute once but can be re-executed with different inputs, while maintaining efficient resource usage through explicit user control. ComfyUI also keeps node states, so each node does not need to trigger again for the next job, if there are no changes to the node (node inputs or the node settings). It is important that we built in a way that comfyUI can detect node states in our nodes and decide whether any of our nodes need to re-trigger when a job is run.
