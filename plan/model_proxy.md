# Technical Specification: ModelProxy Class Implementation

## 1. Overview

The `ModelProxy` class will encapsulate model state and configuration to support future backend adapter patterns while maintaining backward compatibility with existing LMStudioCaptioner functionality. This implementation aligns with ComfyUI's execution model where nodes execute once but can be reused across workflows.

## 2. Requirements (Based on Revised Plan)

### Core Functionalities:
- **State Management**: Track current model instance, configuration, loading/unloading status
- **Configuration Storage**: Store model parameters like temperature, seed, keepModelInMemory flags
- **Resource Management**: Handle VRAM/VRAM unloading with reference counting specific to ComfyUI workflow execution
- **Backend Abstraction**: Prepare architecture for multiple backend support (LM Studio, OpenAI API protocol standard)
- **ComfyUI Integration**: Work seamlessly with ComfyUI's node execution model

### Design Principles:
- **Modularity**: Minimal coupling between components
- **Extensibility**: Easy to add new backends later  
- **Backward Compatibility**: Existing nodes should continue working unchanged
- **Reference Counting**: Proper resource tracking across multiple node instances using shared models for workflow optimization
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
- Reference counting mechanism for sharing model instances across nodes to enable workflow optimization
- Resource lifecycle control with distinction between RAM retention and VRAM cleanup

### 3.2 Class Interface: ModelBackendInterface

The abstract `ModelBackendInterface` will define the contract that all backend implementations must follow, ensuring consistency across different LLM/VL services while maintaining ComfyUI compatibility.

### 3.3 Class Interface: LMStudioBackend

The concrete `LMStudioBackend` class will implement the specific logic required for LM Studio integration, adapting existing functionality to work with the new proxy architecture.

### 3.4 Class Interface: ModelRegistry

The `ModelRegistry` singleton class will provide centralized management of active model instances, enabling:
- Unique identification of model instances based on name and configuration
- Reference tracking across shared models in workflows  
- Resource cleanup when no longer referenced by any nodes
- Efficient retrieval of existing model proxies to avoid duplicate loading

## 4. Implementation Plan

### Sprint 1: Core ModelProxy Class and Registry

#### Tasks:
- Define `ModelProxy` class with all required attributes, properties, and methods for state management
- Implement reference counting system for resource tracking across node instances  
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
- Develop test cases for reference counting behavior with shared models  
- Validate VRAM loading/unloading works correctly in ComfyUI context
- Ensure backward compatibility with existing workflows
- Create comprehensive testing suite for edge cases

## 5. Integration Context with ComfyUI Workflow Execution

### Loader Node Behavior (Single Execution):
1. **On Execution**: Creates/loads ModelProxy via `load_model()`  
2. **Reference Counting**: Increments reference count when shared across nodes
3. **Configuration Transfer**: Passes configuration parameters to inference node
4. **Resource Management**: Handles VRAM offloading only at model loading time (when model is needed by the inference node)

### Inference Node Behavior (Multiple Executions):
1. **On First Execution**:
   - Receives ModelProxy object with config  
   - Increments reference count when accessed
   - Uses the loaded model instance for inference 
2. **Per Execution**: Processes single- or batch of images/texts using configured backend
3. **After Execution**: Decides whether to unload based on `unload_after_execution` flag:
   - If True: calls `decrement_reference()` and potentially unloads if no refs remain  
   - If False: keeps model loaded for subsequent inference nodes in workflow

Functionally, the inference node can be compared to the ComfyUI "KSampler" node, etc. Which takes a model input, from Load Checkpoint node (which can be compared to our model loader node). Actual model loading/ reload after swap happens on demand, when the infernece node is triggered, using ComfyUI's built in resource management functions, with offloading/swap events. We should build in a similar way, relying on existing ComfyUI framework integration and handlers.

### Resource Management Flow:
```
Loader Node → [Load Model] → Create ModelProxy with reference count = 1
           ↓
Inference Node A (first) → Use proxy, increment ref count to 2
           ↓
Inference Node B (second) → Use same proxy, reference count = 3  
           ↓
Inference Node C (final) → Decrement reference count to 2 
           ↓  
[Unload only if keep_model_in_memory=False and ref_count=0]
```

## 6. Reference Counting Purpose in ComfyUI Context

The reference counting system serves a specific purpose beyond simple resource cleanup, particularly for workflow optimization:

**Primary Value: Workflow Optimization**
- **Shared Model Usage**: When multiple inference nodes need to use the same model (e.g., processing images through multiple stages), they can safely share one instance
- **Avoid Duplicate Loading**: Instead of each node loading the model separately, reference counting ensures only one load operation occurs for shared models 
- **ComfyUI Integration Benefit**: Works with ComfyUI's existing resource management system where it may swap models between VRAM and RAM based on available resources

**Workflow-Specific Scenarios:**
1. **Pipeline Stages**: A workflow might have multiple inference nodes processing the same vision model - reference counting ensures shared usage
2. **Conditional Branching**: Different branches of a workflow that use the same model can safely share references without re-loading
3. **Memory Management Coordination**: The system coordinates with ComfyUI's memory swapping mechanisms to avoid unnecessary load/unload cycles

**Key Distinction from Simple Cleanup:**
The reference counting does NOT force immediate unloading when inference nodes finish - it simply tracks how many nodes are actively using the model. The actual VRAM management decisions (when to unload) remain controlled by:
- `unload_after_execution` flags on individual inference nodes
- ComfyUI's built-in memory swapping behavior based on available resources  
- Manual unload control via dedicated node when needed

## 7. Expected Benefits in ComfyUI Context

1. **Improved Resource Management**: Automatic loading/unloading based on references instead of manual intervention
2. **Shared Model Instances**: Multiple inference nodes can safely use same model without duplicate loads  
3. **ComfyUI-Compatible Lifecycle**: Aligns with node execution patterns where loaders run once, inferences may run multiple times
4. **Cleaner Architecture**: Separation between model logic and resource management
5. **Better Debugging**: Clear state tracking for debugging memory issues in workflow context

## 8. Risk Mitigation  

1. **Backward Compatibility**: All existing workflows must continue working unchanged  
2. **Reference Counting Bugs**: Thorough testing needed to prevent memory leaks or premature unloads
3. **Thread Safety**: Ensure proxy objects can be safely shared across nodes (ComfyUI executes in single-threaded context)
4. **Error Handling**: Robust error handling for backend failures or model loading issues
5. **Memory Management**: Proper coordination between ComfyUI's model management and backend-specific unloading

## 9. Key Implementation Notes

### Configuration Transfer:
- Loader nodes forward config parameters (seed, keepModelInMemory) to inference nodes 
- These become part of the ModelProxy configuration that gets used for inference
- The "keep in memory" flag is preserved as a proxy attribute rather than being controlled by individual nodes 

### Unload Control:
- Inference node controls `unload_after_execution` behavior (True/False)
- This determines if model should be immediately unloaded after this execution  
- If False, model stays available for subsequent inference steps in the workflow
- Reference counting ensures proper coordination with ComfyUI's memory management system

Importantly, the approach aligns with ComfyUI's workflow semantics where nodes execute once but can be re-executed with different inputs, while maintaining efficient resource usage through shared references. ComfyUI also keeps node states, so each node does not need to trigger again for the next job, if there are no changes to the node (node inputs or the node settings).