# AutoCaption Package Implementation Documentation

## Project Overview

### Project Name: AutoCaption

### Core Vision
A modular automation and batch processing engine for ComfyUI that leverages LLM/VLM backend capabilities to enable workflow automation, batch processing, dataset handling, and AI-enabled workflow automation.

## Package Structure

```
AutoCaption/
├── __init__.py                 # Main package initialization
├── core/                       # Core architecture components  
│   ├── __init__.py             # Core package exports  
│   └── model_proxy.py          # Model proxy and resource management system
├── nodes/                      # All node implementations  
│   ├── __init__.py             # Node exports and registration
│   ├── text_utils.py           # Text manipulation utilities
│   ├── inference.py            # Future inference engine (placeholder)
│   ├── utils.py                # Utility nodes (PrintText, ListItemSelector)
│   └── legacy_lms.py           # Legacy LMStudio functionality for compatibility
├── js/                         # Frontend JavaScript extensions
│   └── show_text.js            # Enhanced text display UI
└── utils/                      # Utility functions and helpers
    └── __init__.py             # Empty placeholder
```

## Current Implementation Status

### Phase 1 - Core Functionality Complete

#### 1. Text Manipulation Nodes (`nodes/text_utils.py`)
- **TextAdder**: Unified text manipulation node with three multiline text boxes:
  - Prefix (added before text)
  - Text (input text to process) 
  - Postfix (added after text)
  - Returns processed list of strings maintaining batch lineage
- **TextReplacer**: Separate find/replace functionality for text transformations
- **ShowText**: Text display and index selection with:
  - Batch visualization capability
  - Index selection (positive/negative) with clamping
  - Visual formatting in ComfyUI UI via JavaScript frontend
  - Proper error handling for edge cases
  - Category: `autocaption/text & utils`

#### 2. Utility Nodes (`nodes/utils.py`)
- **PrintText**: Utility node that prints text strings to console (for debugging)
- **ListItemSelector**: Helper node to pick a specific item by index from a list

#### 3. Legacy Compatibility (`nodes/legacy_lms.py`)
- **LMStudioCaptioner**: Full replacement of original captioning functionality  
- Maintains all original logic while being properly modularized
- Uses new package structure and imports
- Preserves full backward compatibility

### Package Integration Status:
- All nodes properly registered with ComfyUI's node system 
- Clean module organization following Python packaging standards
- Legacy node fully functional and compatible
- New modular architecture ready for expansion

## Technical Architecture

### Inheritance & Base Classes
Text manipulation nodes inherit from `BaseTextNode` which provides:
- Generic `IS_CHANGED` method for cache invalidation
- Shared processing logic for text transformations

### ComfyUI Integration Patterns

#### Node Registration (`__init__.py`):
```python
NODE_CLASS_MAPPINGS = {
    "AutoCaptionTextAdder": TextAdder,
    "AutoCaptionTextReplacer": TextReplacer, 
    "AutoCaptionShowText": ShowText,
    "AutoCaptionPrintText": PrintText,
    "AutoCaptionListItemSelector": ListItemSelector,
    "AutoCaptionLMStudioCaptioner": LMStudioCaptioner
}
```

#### Category Organization:
- `autocaption/text & utils` - Text manipulation utilities, logic, selection
- `autocaption/debug` - Debugging and utility tools
- `autocaption` - Main nodes

## Node Design Split (Loader + Inference)

For this project, the LLM/VL workflow is intentionally split into a **loader node** and an **inference node** to match ComfyUI execution semantics and resource control.

### Loader Node
- Responsible for resolving configuration and creating/loading the model.
- Outputs a `ModelProxy` object, which encapsulates backend selection, model identity, and configuration.
- Executes once per input change, caching the `ModelProxy` for reuse by downstream nodes.
#### Loader Types
- **SDK-based loaders**: Use backend-specific SDKs for programmatic access (full system context, richer controls).
- **API-based loaders**: Use standardized HTTP APIs only (limited to what the API exposes).
  - Target the most common API standards in a single node where possible (e.g., OpenAI-compatible REST, Ollama).
  - API loaders can still point at local deployments, but are constrained to the API contract.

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

## Code Structure Details

### TextAdder Node Example:
```python
class TextAdder(BaseTextNode):
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "prefix": ("STRING", {"multiline": True, "default": ""}),  
                "postfix": ("STRING", {"multiline": True, "default": ""})
            }
        }
    # Process text with prefix/postfix
```

### TextReplacer Node:
```python
class TextReplacer(BaseTextNode):
    @classmethod 
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
                "find": ("STRING", {"multiline": True, "default": ""}),
                "replace": ("STRING", {"multiline": True, "default": ""})
            }
        }
    # Replace all occurrences of find string with replace string
```

### ShowText Node Features:
- Displays batched text in visual boxes via JavaScript frontend
- Index selection (0 = first item, -1 = last item)
- Proper handling of empty/None inputs  
- Maintains input lineage for batch processing

## Current Limitations & Future Roadmap

### Phase 2 Requirements (In Progress):
1. **Model Proxy Architecture**: Shared model instance management with load params/hook to loaded model
   - Planning to implement through `core/model_proxy.py` module  
   - Includes ModelProxy class and ModelRegistry for resource tracking
2. **Backend Adapter Pattern**: Support for multiple LLM/VLM backends beyond LMStudio  
   - Backend abstraction layer design in progress
   - Base classes designed to support future backends using the industry standard protocol "OpenAI API" (The library, not actually inferencing with OpenAI's servers)
   - Existing LMStudio backend integration planned

### Phase 3 Requirements:
1. **Dataset Nodes**: Input/output capabilities for image/text datasets  
2. **Progress Bar Integration**: Visual feedback for batch processing
3. **Dynamic Memory Management**: Smart resource allocation between backends

### Phase 4 Requirements:
1. **Conditional Logic Nodes**: Branching based on text output or conditions
2. **Manual Unload Controls**: Explicit VRAM management capabilities
3. **Advanced Workflow Construction Tools**

## Key Design Principles Implemented

### Modularity
- Each functionality area in dedicated modules  
- Clear separation of concerns (text utils, inference, utilities)

### Extensibility 
- Base classes for shared functionality
- Clean interfaces that support future expansion

### Backward Compatibility
- Legacy nodes maintained for existing workflows
- All APIs preserved where possible

### ComfyUI Integration
- Proper node registration and categorization  
- Standard ComfyUI input/output patterns

## Testing & Validation Status

### Functionality Verified:
- TextAdder: Prefix/postfix functionality works correctly
- TextReplacer: Find/replace operations work as expected
- ShowText: Batch display and index selection functional  
- PrintText: Console output functionality verified
- ListItemSelector: Index selection works properly
- Legacy LMStudioCaptioner: Full backward compatibility maintained

### Technical Validation:
- All module imports work correctly in ComfyUI environment
- Node registration complete with proper category organization
- JavaScript frontend integration functional
- No runtime errors or crashes detected

## Next Steps for Development

### Phase 2 - Model Proxy Architecture (In Progress)
1. Design and specification of `ModelProxy` class to encapsulate model state and configuration  
2. Implementation plan for `ModelRegistry` with explicit resource management system
3. Backend adapter pattern design that supports multiple LLM/VLM backends
4. Refactoring strategy for LMStudioCaptioner to use new architecture instead of direct VRAM management

### Phase 3 - Automation Systems
1. Dataset input/output node implementations
2. Progress bar integration for long-running operations
3. Dynamic memory management system  

### Phase 4 - Logic Controls
1. Conditional branching based on text output  
2. Manual unload controls for explicit VRAM management

## Summary for New Developers

This package represents the first phase of a comprehensive automation solution built on ComfyUI's visual programming paradigm. It provides essential building blocks:

- Text manipulation capabilities (prefix/postfix/replacer)
- Batch processing visualization  
- Utility tools (debug printing, list selection)
- Legacy system compatibility
- Modular architecture ready for expansion

The codebase is organized in a way that makes it easy to extend functionality while maintaining stability and performance. All current nodes are fully functional and can be used immediately in ComfyUI workflows.

## Important Implementation Notes

### Backend Adapter Design
When implementing the backend adapter pattern:
- The system will support OpenAI API standard where possible for consistency  
- Individual backends may require specific configuration handling
- Model setup and inference should both be standardized to the extent possible
- Future backend integrations will follow a similar adapter pattern

The planned implementation includes proper model proxy management that aligns with ComfyUI's execution model. Loader nodes manage resource loading while inference nodes handle explicit unloading control, ensuring efficient memory usage in workflow contexts.

### Resource Management Logic (ComfyUI Context)
Based on detailed ComfyUI behavior analysis:

#### Loading and Unloading Separation:
- **Model Loader Nodes** (executed once per input change): 
  - Load models into memory using configured parameters
  - Create ModelProxy objects with proper configuration including `keepModelInMemory` flag (this is LM Studio specific. There may be a general equivalent in the OpenAI API standard) 
  - Forward proxies to inference nodes for usage

- **Inference Nodes** (execute multiple times in workflow):
  - Receive existing ModelProxy instances
  - Process input using model resources 
  - Handle unloading behavior based on their own `unload_after_execution` setting:
    - If True: immediately unload after processing 
    - If False: keep model in memory for subsequent inference nodes in workflow. Also typically used, if the system has enough VRAM so it does not need to unload to make room for the ComfyUI diffusion models.

#### Memory Management Strategy:
The current design follows these key principles:

**Keep Model In Memory Flag (`keepModelInMemory`)**
- Controlled by loader node configuration
- Determines whether to maintain the model in System RAM after VRAM unload 
- This parameter is NOT controlled by unloading decisions, but rather by initial loading preferences, telling LM Studio whether to keep the model in RAM when swapped out of VRAM.

**Unload After Execution Control**  
- Controlled by inference nodes via dedicated boolean parameter
- Explicitly determines if a model should be unloaded from VRAM (but may remain in RAM)
- Separate control mechanism that allows for flexible workflow management

**Explicit Resource Management**
- No automatic reference counting or cleanup logic is implemented
- All loading/unloading is explicitly controlled through node parameters, or by ComfyUI's resource management system, when ComfyUI needs the resources.
- Shared models across loader/inference nodes are handled by the ModelRegistry which manages unique instances based on configuration

This design perfectly aligns with the ComfyUI paradigm where nodes execute once but can be re-executed and shared across workflows. The model proxy system ensures efficient memory usage without aggressive loading/unloading, while respecting user-defined workflow patterns for resource sharing. 
An important note, is the current implementation in the legacy version, where ComfyUI models are always unloaded prior to the LMS model load. This is the quick fix for a problem where the VRAM could not hold both ComfyUI models and the LMS models at the same time, but we may want to intelligently decide whether we need to unload either (both when LMS models should be used, and when ComfyUI models should be used), depending on the VRAM required by either, and whether all can be held at the same time. So our Unload and vram swap functionality should integrate with the existing ComfyUI memory handlers, so the memory can be allocated/swapped on demand by the underlying logic in ComfyUI execution, and not cause OOM crash.

The implementation specifically addresses these requirements:
- Loader node controls `keepModelInMemory` flag (System RAM caching)  
- Inference nodes control `unload_after_execution` behavior
- Shared models across loader/inference node instances through explicit ModelProxy management
- Proper handling of scenarios where model needs to be kept loaded for multiple inference steps before final unloading
- Dedicated manual unload flow-through node planned for explicit VRAM management at workflow points

## Coding Style:
The code should be written at an intermediate python level, and be maintainable by an intermediate python developer. We Should keep docstrings and comments where it would needed (not overly verbose, so the code can be understood and maintained in the future. Don't comment obvious lines, but make comments by functional blocks).
Don't implement highly complex pythonic patterns or advanced shortcuts. Code readability is more important than trading "saving a few lines" for "reduced readability"
Use OOP, shared resource functions, class inheritance / shared baseclass is ok. Singletons ok when it makes sense. Use comfyui programming context and assumptions.
Incremental steps: Only change requested features, updates, additions, etc. Do not touch unrelated lines. Keep code as it is, except for the lines that we need to change/add/remove as per the active request.
