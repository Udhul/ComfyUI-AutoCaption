# ComfyUI Caption Node Plugin - Technical Requirements

## Overview
Create a minimal ComfyUI custom node plugin that provides image captioning functionality using the LM Studio Python SDK.

## Functional Requirements

### Input/Output Specifications
1. **Single Input Connector**:
   - Type: `IMAGE` (supports both single images and batches)
   - Accepts output from standard ComfyUI nodes like "Load Image" or batch processing nodes

2. **Single Output Connector**:
   - Type: `STRING` or `STRINGS` (automatically matches input type):
     - Single image → STRING output
     - Batch of images → STRINGS list output (one caption per image)

### Widgets (Node UI)
1. **Model Selector**:
   - Dropdown containing all available vision-language models from LM Studio
   - Dynamically populated on node initialization using `lms.list_models()`

2. **Instructions Input**:
   - Text input box for custom prompt instructions
   - Default value: "Caption this image"

### Processing Behavior
1. **Model Management**:
   - Load model only when processing is triggered (on execution)
   - Unload model immediately after processing completes
   - Ensure no VRAM leaks between executions

2. **Processing Flow**:
   - For single images:
     1. Convert tensor to PIL Image
     2. Prepare image handle for LM Studio
     3. Generate caption using selected model
     4. Return as STRING output
   - For batches:
     1. Process each image sequentially
     2. Return list of captions (STRINGS) in same order as input

## Technical Requirements

### Implementation Details
1. **LM Studio Integration**:
   ```python
   import lmstudio as lms

   # Model loading/unloading pattern
   def load_model(model_name):
       if not hasattr(self, '_current_model') or self._current_model != model_name:
           self.unload_model()
           self.model = lms.llm(model_name=model_name)
           self._current_model = model_name

   def unload_model():
       if hasattr(self, 'model') and self.model:
           self.model.unload()
           del self.model
   ```

2. **Vision-Language Model Selection**:
   ```python
   # Helper function to get available models
   def get_available_models():
       from lmstudio import list_downloaded_models
       try:
           models = list_downloaded_models()
           return [m.name for m in models if getattr(m.info, 'vision', False)]
       except:
           return []

   # Model selection dropdown should only show VL-capable models
   @classmethod
   def INPUT_TYPES(cls):
       available_models = cls.get_available_models()
       return {
           "required": {
               "image": ("IMAGE",),
               "instructions": ("STRING", {"default": "Caption this image"}),
               "model_name": (available_models, {"default": available_models[0] if available_models else ""}),
           },
       }
   ```

3. **Input Handling**:
   - Use ComfyUI's standard image handling patterns
   - Support both torch tensors (C, H, W) format and batches

4. **Output Formatting**:
   ```python
   def process(self, image_input):
       if isinstance(image_input, torch.Tensor):
           # Single image case
           return self._caption_single_image(image_input)
       else:
           # Batch case - assume list/tuple of tensors
           return [self._caption_single_image(img) for img in image_input]
   ```

### Performance Requirements
1. **Memory Efficiency**:
   - Model must be unloaded after each execution
   - No persistent model instances between runs

2. **Execution Time**:
   - Caption generation should complete within reasonable time (<30s per image)
   - Batch processing should maintain consistent performance

## Error Handling
1. **Model Availability**:
   - If no VL models are available, node should give warning and fail to execute (block downstream workflow)

2. **Graceful Degradation**:
   - If captioning fails, return empty string for affected images
   - Log errors without crashing the workflow

3. **Input Validation**:
   - Verify image tensors have valid shape (C, H, W) and values
   - Handle edge cases (empty inputs, zero-sized batches)

## Compatibility Requirements
1. **ComfyUI Version**: Must work with current stable release
2. **LM Studio SDK**: Requires latest version supporting vision-language models
3. **Python Environment**: Compatible with ComfyUI's Python environment

## Testing Criteria
1. **Unit Tests**:
   - Single image processing
   - Batch processing (various sizes)
   - Model loading/unloading cycle

2. **Integration Tests**:
   - Works in sample workflows
   - Compatible with common image source nodes
   - Proper output connection handling
